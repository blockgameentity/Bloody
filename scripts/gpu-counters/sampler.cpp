// Device-wide GPU hardware counters over time (CUPTI PM sampling): what the shader cores do while any process, a Vulkan one
// included, uses the GPU. Built and started by `scripts/gpu-counters/run`. Needs admin rights to sample
// (`RmProfilingAdminOnly: 1`); `list` and `describe` need none.
//
//   sampler list [chip]                      every metric of the chip
//   sampler describe <chip> <metric>...      what a metric is, and how many passes the set takes
//   sampler sample <seconds> <interval ns> <out.tsv> <metric>...
//   sampler serve <dir> <hours>   one admin start, several measurements: reads `<dir>/request.1`, `.2`, ... holding
//                                 `<seconds> <interval ns> <name> <metric>...`, writes `<dir>/<name>.tsv` and `.done`; ends at
//                                 `<dir>/quit` or after <hours>. It writes files as the user who ran sudo and only samples.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <thread>
#include <vector>
#include <csignal>
#include <fcntl.h>
#include <unistd.h>
#include <sys/wait.h>
#include <cuda.h>
#include <cupti_result.h>
#include <cupti_target.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>

static volatile sig_atomic_t g_stop = 0;
static void on_signal(int) { g_stop = 1; }

static void check(CUptiResult r, const char* what) {
    if (r == CUPTI_SUCCESS) return;
    const char* s = "?";
    cuptiGetResultString(r, &s);
    fprintf(stderr, "%s: %s (%d)\n", what, s, (int)r);
    exit(2);
}
#define P(type, name) type name = {type##_STRUCT_SIZE}

static void init_profiler() {
    P(CUpti_Profiler_Initialize_Params, p);
    check(cuptiProfilerInitialize(&p), "cuptiProfilerInitialize");
}
static CUpti_Profiler_Host_Object* host(const char* chip, const std::vector<uint8_t>* avail) {
    P(CUpti_Profiler_Host_Initialize_Params, p);
    p.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    p.pChipName = chip;
    p.pCounterAvailabilityImage = avail ? avail->data() : nullptr;
    p.pSinglePassMetricSetName = getenv("GPU_COUNTER_SET"); // e.g. TriageCompute; `sets` lists them
    check(cuptiProfilerHostInitialize(&p), "cuptiProfilerHostInitialize");
    return p.pHostObject;
}
static std::vector<uint8_t> config(CUpti_Profiler_Host_Object* h, std::vector<const char*>& m, size_t* passes) {
    P(CUpti_Profiler_Host_ConfigAddMetrics_Params, a);
    a.pHostObject = h; a.ppMetricNames = m.data(); a.numMetrics = m.size();
    check(cuptiProfilerHostConfigAddMetrics(&a), "ConfigAddMetrics (a metric the chip lacks?)");
    P(CUpti_Profiler_Host_GetConfigImageSize_Params, s);
    s.pHostObject = h;
    check(cuptiProfilerHostGetConfigImageSize(&s), "GetConfigImageSize");
    std::vector<uint8_t> img(s.configImageSize);
    P(CUpti_Profiler_Host_GetConfigImage_Params, g);
    g.pHostObject = h; g.configImageSize = img.size(); g.pConfigImage = img.data();
    check(cuptiProfilerHostGetConfigImage(&g), "GetConfigImage");
    P(CUpti_Profiler_Host_GetNumOfPasses_Params, n);
    n.configImageSize = img.size(); n.pConfigImage = img.data();
    check(cuptiProfilerHostGetNumOfPasses(&n), "GetNumOfPasses");
    *passes = n.numOfPasses;
    return img;
}

static int list(const char* chip) {
    auto* h = host(chip, nullptr);
    for (int t = 0; t < CUPTI_METRIC_TYPE__COUNT; t++) {
        P(CUpti_Profiler_Host_GetBaseMetrics_Params, b);
        b.pHostObject = h; b.metricType = (CUpti_MetricType)t;
        check(cuptiProfilerHostGetBaseMetrics(&b), "GetBaseMetrics");
        for (size_t i = 0; i < b.numMetrics; i++) {
            P(CUpti_Profiler_Host_GetMetricProperties_Params, q);
            q.pHostObject = h; q.pMetricName = b.ppMetricNames[i];
            if (cuptiProfilerHostGetMetricProperties(&q) != CUPTI_SUCCESS) q.pDescription = "";
            printf("%d\t%s\t%s\n", t, b.ppMetricNames[i], q.pDescription ? q.pDescription : "");
        }
    }
    return 0;
}

static int sample(double secs, uint64_t ns, const char* out, std::vector<const char*> m) {
    if (cuInit(0) != CUDA_SUCCESS) { fprintf(stderr, "cuInit failed\n"); return 2; }
    P(CUpti_Device_GetChipName_Params, c);
    c.deviceIndex = 0;
    check(cuptiDeviceGetChipName(&c), "GetChipName");
    P(CUpti_PmSampling_GetCounterAvailability_Params, av);
    av.deviceIndex = 0;
    check(cuptiPmSamplingGetCounterAvailability(&av), "GetCounterAvailability");
    std::vector<uint8_t> avail(av.counterAvailabilityImageSize);
    av.pCounterAvailabilityImage = avail.data();
    check(cuptiPmSamplingGetCounterAvailability(&av), "GetCounterAvailability");
    auto* h = host(c.pChipName, &avail);
    size_t passes = 0;
    auto img = config(h, m, &passes);
    if (passes != 1) { fprintf(stderr, "these metrics take %zu passes; sampling needs 1\n", passes); return 3; }

    P(CUpti_PmSampling_Enable_Params, e);
    e.deviceIndex = 0;
    check(cuptiPmSamplingEnable(&e), "PmSamplingEnable (admin rights?)");
    auto* o = e.pPmSamplingObject;
    P(CUpti_PmSampling_SetConfig_Params, sc);
    sc.pPmSamplingObject = o; sc.configSize = img.size(); sc.pConfig = img.data();
    sc.hardwareBufferSize = 256u << 20; sc.samplingInterval = ns;
    sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    sc.hwBufferAppendMode = CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_OLDEST;
    check(cuptiPmSamplingSetConfig(&sc), "PmSamplingSetConfig");
    P(CUpti_PmSampling_GetCounterDataSize_Params, ds);
    ds.pPmSamplingObject = o; ds.pMetricNames = m.data(); ds.numMetrics = m.size(); ds.maxSamples = 20000;
    check(cuptiPmSamplingGetCounterDataSize(&ds), "GetCounterDataSize");
    std::vector<uint8_t> data(ds.counterDataSize);
    auto reset = [&] {
        P(CUpti_PmSampling_CounterDataImage_Initialize_Params, i);
        i.pPmSamplingObject = o; i.counterDataSize = data.size(); i.pCounterData = data.data();
        check(cuptiPmSamplingCounterDataImageInitialize(&i), "CounterDataImageInitialize");
    };
    reset();
    FILE* f = fopen(out, "w");
    if (!f) { perror(out); return 2; }
    timespec rt{}, mo{};
    clock_gettime(CLOCK_REALTIME, &rt); clock_gettime(CLOCK_MONOTONIC, &mo);
    fprintf(f, "# started unix_ns=%lld mono_ns=%lld interval_ns=%llu chip=%s\nstart\tend", rt.tv_sec * 1000000000LL + rt.tv_nsec,
            mo.tv_sec * 1000000000LL + mo.tv_nsec, (unsigned long long)ns, c.pChipName);
    for (auto* x : m) fprintf(f, "\t%s", x);
    fprintf(f, "\n");
    P(CUpti_PmSampling_Start_Params, st);
    st.pPmSamplingObject = o;
    check(cuptiPmSamplingStart(&st), "PmSamplingStart");
    std::vector<double> v(m.size());
    size_t total = 0; bool overflow = false;
    auto drain = [&] {
        for (;;) {
            P(CUpti_PmSampling_DecodeData_Params, d);
            d.pPmSamplingObject = o; d.pCounterDataImage = data.data(); d.counterDataImageSize = data.size();
            check(cuptiPmSamplingDecodeData(&d), "DecodeData");
            overflow |= d.overflow;
            P(CUpti_PmSampling_GetCounterDataInfo_Params, in);
            in.pCounterDataImage = data.data(); in.counterDataImageSize = data.size();
            check(cuptiPmSamplingGetCounterDataInfo(&in), "GetCounterDataInfo");
            for (size_t i = 0; i < in.numCompletedSamples; i++) {
                P(CUpti_PmSampling_CounterData_GetSampleInfo_Params, s);
                s.pPmSamplingObject = o; s.pCounterDataImage = data.data(); s.counterDataImageSize = data.size(); s.sampleIndex = i;
                check(cuptiPmSamplingCounterDataGetSampleInfo(&s), "GetSampleInfo");
                P(CUpti_Profiler_Host_EvaluateToGpuValues_Params, ev);
                ev.pHostObject = h; ev.pCounterDataImage = data.data(); ev.counterDataImageSize = data.size(); ev.rangeIndex = i;
                ev.ppMetricNames = m.data(); ev.numMetrics = m.size(); ev.pMetricValues = v.data();
                check(cuptiProfilerHostEvaluateToGpuValues(&ev), "EvaluateToGpuValues");
                fprintf(f, "%llu\t%llu", (unsigned long long)s.startTimestamp, (unsigned long long)s.endTimestamp);
                for (double x : v) fprintf(f, "\t%.6g", x);
                fprintf(f, "\n");
            }
            total += in.numCompletedSamples;
            reset();
            if (d.decodeStopReason != CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL) break;
        }
    };
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(secs);
    while (!g_stop && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        drain();
    }
    P(CUpti_PmSampling_Stop_Params, sp);
    sp.pPmSamplingObject = o;
    check(cuptiPmSamplingStop(&sp), "PmSamplingStop");
    drain();
    P(CUpti_PmSampling_Disable_Params, di);
    di.pPmSamplingObject = o;
    check(cuptiPmSamplingDisable(&di), "PmSamplingDisable");
    fclose(f);
    printf("%zu samples%s\n", total, overflow ? " (the hardware buffer overflowed: samples are missing)" : "");
    return 0;
}

static int sets(const char* chip) {
    P(CUpti_Profiler_Host_GetSinglePassSets_Params, p);
    p.pChipName = chip;
    check(cuptiProfilerHostGetSinglePassSets(&p), "GetSinglePassSets");
    p.ppSinglePassSets = (const char**)calloc(p.numOfSinglePassSets + 1, sizeof(char*));
    check(cuptiProfilerHostGetSinglePassSets(&p), "GetSinglePassSets");
    for (size_t i = 0; i < p.numOfSinglePassSets; i++) printf("%s\n", p.ppSinglePassSets[i]);
    return 0;
}

static int serve(const std::string& dir, double hours) {
    const char *u = getenv("SUDO_UID"), *g = getenv("SUDO_GID");
    const uid_t uid = u ? atoi(u) : getuid();
    const gid_t gid = g ? atoi(g) : getgid();
    auto as_user = [&] { if (geteuid() == 0 && (setegid(gid) || seteuid(uid))) exit(2); };
    auto as_root = [&] { if (getuid() == 0 && (seteuid(0) || setegid(0))) exit(2); };
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(hours * 3600);
    as_user();
    unsigned last = 0; // requests are numbered files: request.1, request.2, ...
    if (FILE* r = fopen((dir + "/ready").c_str(), "w")) fclose(r);
    while (!g_stop && std::chrono::steady_clock::now() < end && access((dir + "/quit").c_str(), F_OK)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        FILE* q = fopen((dir + "/request." + std::to_string(last + 1)).c_str(), "r");
        if (!q) continue;
        last++;
        std::vector<std::string> w;
        char word[256];
        while (fscanf(q, "%255s", word) == 1) w.push_back(word);
        fclose(q);
        if (w.size() < 4 || w[2].find('/') != std::string::npos || w[2][0] == '.') { fprintf(stderr, "bad request\n"); continue; }
        const std::string base = dir + "/" + w[2];
        const int out = open((base + ".tsv").c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0644);
        if (out < 0) { perror(base.c_str()); continue; }
        const pid_t pid = fork();
        if (pid == 0) {
            as_root();
            const std::string fd = "/proc/self/fd/" + std::to_string(out);
            std::vector<const char*> m;
            for (size_t i = 3; i < w.size(); i++) m.push_back(w[i].c_str());
            init_profiler();
            exit(sample(atof(w[0].c_str()), strtoull(w[1].c_str(), nullptr, 10), fd.c_str(), m));
        }
        close(out);
        int st = -1;
        waitpid(pid, &st, 0);
        if (FILE* d = fopen((base + ".done").c_str(), "w")) { fprintf(d, "%d\n", st); fclose(d); }
    }
    return 0;
}

int main(int n, char** a) {
    std::string cmd = n > 1 ? a[1] : "";
    if (cmd == "sets") { init_profiler(); return sets(n > 2 ? a[2] : "AD102"); }
    if (cmd == "list") { init_profiler(); return list(n > 2 ? a[2] : "AD102"); }
    if (cmd == "describe" && n > 3) {
        init_profiler();
        std::vector<const char*> m(a + 3, a + n);
        auto* h = host(a[2], nullptr);
        for (auto* x : m) {
            P(CUpti_Profiler_Host_GetMetricProperties_Params, q);
            q.pHostObject = h; q.pMetricName = x;
            check(cuptiProfilerHostGetMetricProperties(&q), x);
            printf("%s [%s, %s]: %s\n", x, q.pHwUnit, q.pDimUnit, q.pDescription);
        }
        size_t p = 0;
        config(h, m, &p);
        printf("%zu pass(es)\n", p);
        return 0;
    }
    if (cmd == "sample" && n > 5) {
        init_profiler();
        return sample(atof(a[2]), strtoull(a[3], nullptr, 10), a[4], std::vector<const char*>(a + 5, a + n));
    }
    if (cmd == "serve" && n > 3) return serve(a[2], atof(a[3]));
    fprintf(stderr, "sampler list [chip] | describe <chip> <metric>... | sample <s> <interval ns> <out.tsv> <metric>...\n");
    return 1;
}
