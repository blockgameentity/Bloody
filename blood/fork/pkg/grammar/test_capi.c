#define _POSIX_C_SOURCE 200809L
#include "blood_grammar.h"

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t make_vocab(const char *const *toks, size_t n, const uint32_t *stops, size_t ns, uint32_t dialect) {
    uint32_t *offs = calloc(n + 1, sizeof(uint32_t));
    size_t total = 0;
    assert(offs);
    for (size_t i = 0; i < n; i++) total += strlen(toks[i]);
    uint8_t *data = total ? malloc(total) : NULL;
    assert(total == 0 || data);
    size_t pos = 0;
    for (size_t i = 0; i < n; i++) {
        size_t l = strlen(toks[i]);
        if (l) memcpy(data + pos, toks[i], l);
        pos += l;
        offs[i + 1] = (uint32_t)pos;
    }
    uint64_t vh = bg_vocab_new_ex(offs, n + 1, data, total, stops, ns, NULL, 0,
                                  (uint32_t)n, BG_FLAG_ZERO_TAIL_PAD, dialect);
    free(offs);
    free(data);
    return vh;
}

static uint64_t make_byte_vocab(uint32_t dialect) {
    uint32_t offs[258];
    uint8_t data[256 + 5];
    memcpy(data, "<eos>", 5);
    offs[0] = 0;
    offs[1] = 5;
    for (int b = 0; b < 256; b++) {
        data[5 + b] = (uint8_t)b;
        offs[2 + b] = (uint32_t)(6 + b);
    }
    uint32_t stop = 0;
    return bg_vocab_new_ex(offs, 258, data, sizeof(data), &stop, 1, NULL, 0,
                           257, BG_FLAG_ZERO_TAIL_PAD, dialect);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1e3 * (double)ts.tv_sec + 1e-6 * (double)ts.tv_nsec;
}

struct WorkerArg {
    uint64_t gh;
    uint32_t mw;
    uint32_t out[16];
    int rc;
};

static void *worker_fn(void *arg) {
    struct WorkerArg *w = (struct WorkerArg *)arg;
    (void)blood_thread_enter();
    uint64_t m = bg_matcher_new(w->gh);
    assert(m != 0);
    const uint8_t pfx[] = "{\"";
    assert(bg_matcher_accept_bytes(m, pfx, 2) == 1);
    w->rc = bg_matcher_fill_bitmask(m, w->out, w->mw);
    bg_matcher_free(m);
    blood_thread_leave();
    return NULL;
}

static void test_lifetime_and_preflight(void) {
    const char *t1[] = {"a", "b", "<eos>"};
    const char *t2[] = {"b", "a", "<eos>"};
    uint32_t stop = 2;
    uint64_t v1 = make_vocab(t1, 3, &stop, 1, BG_DIALECT_XGRAMMAR);
    uint64_t v2 = make_vocab(t2, 3, &stop, 1, BG_DIALECT_XGRAMMAR);
    assert(v1 != 0 && v2 != 0);
    assert(bg_vocab_size(v1) == 3);
    assert(bg_vocab_mask_words(v1) == 1);

    const char *eb = "root ::= \"a\"";
    int32_t err = 0;
    uint64_t g1 = bg_compile_ebnf_ex(v1, (const uint8_t *)eb, strlen(eb), (const uint8_t *)"root", 4, &err, 1);
    uint64_t g2 = bg_compile_ebnf_ex(v2, (const uint8_t *)eb, strlen(eb), (const uint8_t *)"root", 4, &err, 1);
    assert(g1 != 0 && g2 != 0 && err == BG_OK);
    uint64_t m1 = bg_matcher_new(g1);
    uint64_t m2 = bg_matcher_new(g2);
    uint64_t m1b = bg_matcher_new(g1);
    assert(m1 && m2 && m1b);

    /* Heterogeneous vocab rejected before advancing m1 */
    uint64_t mix[2] = {m1, m2};
    int32_t toks[2] = {0, 0};
    uint32_t bm[2] = {0, 0};
    assert(bg_accept_and_fill_batch(mix, 2, toks, 2, bm, 2, 1) == BG_ERR_VOCAB_MISMATCH);
    assert(bg_matcher_is_complete(m1) == 0);

    /* Duplicate handle, invalid handle, short flags, short mask, stride 0 */
    uint64_t dup[2] = {m1, m1};
    assert(bg_accept_and_fill_batch(dup, 2, toks, 2, bm, 2, 1) == BG_ERR_ARGS);
    uint64_t bad[2] = {m1, 0xdeadbeefULL};
    assert(bg_accept_and_fill_batch(bad, 2, toks, 2, bm, 2, 1) == BG_ERR_HANDLE);
    uint64_t ok2[2] = {m1, m1b};
    uint8_t sflag[1] = {0};
    assert(bg_accept_and_fill_batch_flags(ok2, 2, toks, 2, bm, 2, 1, sflag, 1) == BG_ERR_ARGS);
    assert(bg_accept_and_fill_batch(ok2, 2, toks, 2, bm, 1, 1) == BG_ERR_ARGS);
    assert(bg_accept_and_fill_batch(ok2, 2, toks, 2, bm, 2, 0) == BG_ERR_ARGS);
    assert(bg_matcher_is_complete(m1) == 0);

    /* step(0, NULL, 0) returns BG_ERR_ARGS without advancing */
    assert(bg_matcher_step(m1, 0, NULL, 0) == BG_ERR_ARGS);
    assert(bg_matcher_is_complete(m1) == 0);

    /* Free vocab while matchers remain live; double-free is safe; public ops fail fast */
    bg_vocab_free(v1);
    bg_vocab_free(v1);
    double t0 = now_ms();
    assert(bg_vocab_size(v1) == 0);
    assert(bg_compile_ebnf_ex(v1, (const uint8_t *)eb, strlen(eb), (const uint8_t *)"root", 4, &err, 1) == 0);
    assert(err == BG_ERR_HANDLE);
    assert(now_ms() - t0 < 50.0);

    /* Live matcher stays operational after vocab_free */
    assert(bg_matcher_probe_token(m1, 0) == 1);
    assert(bg_matcher_step(m1, 0, bm, 1) == BG_OK);
    assert(bg_matcher_is_complete(m1) == 1);
    uint64_t mc = bg_matcher_clone_reset(m1);
    assert(mc != 0 && bg_matcher_probe_token(mc, 0) == 1);

    bg_matcher_free(mc);
    bg_matcher_free(m1b);
    bg_matcher_free(m1);
    bg_matcher_free(m1);
    bg_grammar_free(g1);
    bg_grammar_free(g1);
    bg_matcher_free(m2);
    bg_grammar_free(g2);
    bg_vocab_free(v2);

    /* Stale handle fails immediately */
    t0 = now_ms();
    assert(bg_matcher_probe_token(m1, 0) == BG_ERR_HANDLE);
    assert(bg_matcher_step(0, 0, NULL, 0) == BG_ERR_HANDLE);
    assert(now_ms() - t0 < 50.0);
}

static void test_grammar_contracts(void) {
    uint64_t v = make_byte_vocab(BG_DIALECT_XGRAMMAR);
    uint32_t mw = bg_vocab_mask_words(v);
    assert(v != 0 && mw == 9);
    int32_t err = 0;

    /* minLength: 0 allows escapes/tabs */
    const char *s_ml0 = "{\"type\":\"string\",\"minLength\":0}";
    uint64_t g_ml0 = bg_compile_json_schema_ex(v, (const uint8_t *)s_ml0, strlen(s_ml0), 0, -1, &err, 1);
    assert(g_ml0 && err == BG_OK);
    uint64_t m = bg_matcher_new(g_ml0);
    const char *ok_s = "\"a\\tb\\nc\\\"d\\\\e\"";
    assert(bg_matcher_accept_bytes(m, (const uint8_t *)ok_s, strlen(ok_s)) == 1);
    assert(bg_matcher_accept_token(m, 0) == 1);
    bg_matcher_free(m);
    bg_grammar_free(g_ml0);

    /* Structural tag excludes:[] */
    const char *s_tag = "{\"type\":\"structural_tag\",\"format\":{\"type\":\"tag\",\"begin\":\"<t>\",\"content\":{\"type\":\"any_text\",\"excludes\":[]},\"end\":\"</t>\"}}";
    uint64_t g_tag = bg_compile_structural_tag(v, (const uint8_t *)s_tag, strlen(s_tag), 0);
    assert(g_tag != 0);
    m = bg_matcher_new(g_tag);
    assert(bg_matcher_accept_bytes(m, (const uint8_t *)"<t>hi</t>", 9) == 1);
    assert(bg_matcher_accept_bytes(m, (const uint8_t *)"z", 1) == 0);
    assert(bg_matcher_accept_token(m, 0) == 1);
    bg_matcher_free(m);
    bg_grammar_free(g_tag);

    /* Deep recursion (40-deep passes, >1024 returns BG_ERR_LIMIT) */
    const char *s_arr = "{\"type\":\"array\"}";
    uint64_t g_arr = bg_compile_json_schema(v, (const uint8_t *)s_arr, strlen(s_arr), 0);
    assert(g_arr != 0);
    m = bg_matcher_new(g_arr);
    for (int i = 0; i < 40; i++) assert(bg_matcher_accept_bytes(m, (const uint8_t *)"[", 1) == 1);
    for (int i = 0; i < 40; i++) assert(bg_matcher_accept_bytes(m, (const uint8_t *)"]", 1) == 1);
    assert(bg_matcher_is_complete(m) == 1);
    assert(bg_matcher_reset(m) == BG_OK);
    int saw_limit = 0;
    for (int i = 0; i < 1030; i++) {
        int32_t rc = bg_matcher_accept_bytes(m, (const uint8_t *)"[", 1);
        if (rc == BG_ERR_LIMIT) { saw_limit = 1; break; }
        assert(rc == 1);
    }
    assert(saw_limit);
    bg_matcher_free(m);
    bg_grammar_free(g_arr);

    /* Fork-mode speculative 256-token rollback ring */
    const char *eb_ab = "root ::= (\"a\" | \"b\")+";
    uint64_t g_ab = bg_compile_ebnf(v, (const uint8_t *)eb_ab, strlen(eb_ab), (const uint8_t *)"root", 4);
    assert(g_ab != 0);
    m = bg_matcher_new(g_ab);
    for (uint32_t i = 0; i < BG_HIST_CAP; i++) assert(bg_matcher_accept_token(m, 1 + 'a') == 1);
    int32_t drafts[2] = {1 + 'a', 1 + 'b'};
    uint32_t dmasks[3 * 9];
    int32_t dval[2] = {-1, -1};
    assert(bg_matcher_speculative_step(m, BG_NO_TOKEN, drafts, 2, dmasks, 27, dval, 2) == 2);
    assert(bg_matcher_rollback(m, BG_HIST_CAP) == BG_OK);
    assert(bg_matcher_is_complete(m) == 0);
    bg_matcher_free(m);
    bg_grammar_free(g_ab);

    /* Trigger bounds & forced accept_bytes */
    const char *eb_a = "root ::= \"a\"";
    uint64_t g_a = bg_compile_ebnf(v, (const uint8_t *)eb_a, strlen(eb_a), (const uint8_t *)"root", 4);
    m = bg_matcher_new(g_a);
    assert(bg_matcher_set_trigger(m, 999, 1) == BG_ERR_ARGS);
    assert(bg_matcher_set_trigger(m, 1 + 'x', 999) == BG_ERR_ARGS);
    assert(bg_matcher_set_trigger(m, 1 + 'x', 1 + 'y') == BG_OK);
    assert(bg_matcher_accept_token(m, 1 + 'y') == 1);
    assert(bg_matcher_accept_bytes(m, (const uint8_t *)"a", 1) == BG_ERR_ARGS);
    bg_matcher_free(m);
    bg_grammar_free(g_a);

    /* 8-thread concurrent cold wave with shared grammar + deferred vocab_free */
    const char *s_obj = "{\"type\":\"object\"}";
    uint64_t g_obj = bg_compile_json_schema(v, (const uint8_t *)s_obj, strlen(s_obj),
                                            BG_FLAG_ANY_WHITESPACE | BG_FLAG_STRICT_MODE | BG_FLAG_HAS_STRICT_OVERRIDE);
    assert(g_obj != 0);
    bg_vocab_free(v);
    pthread_t th[8];
    struct WorkerArg args[8];
    for (int i = 0; i < 8; i++) {
        memset(&args[i], 0, sizeof(args[i]));
        args[i].gh = g_obj;
        args[i].mw = mw;
        assert(pthread_create(&th[i], NULL, worker_fn, &args[i]) == 0);
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(th[i], NULL);
        assert(args[i].rc == BG_OK);
        int32_t fd = -2;
        assert(bg_shadow_compare_step(args[i].out, mw, args[0].out, mw, 257, &fd, 1) == 0 && fd == -1);
    }
    bg_grammar_free(g_obj);
}

static void test_override_and_unicode(void) {
    const char *toks[] = {"a", "b", "\"", "<end>"};
    uint32_t def_s = 3;
    uint32_t ov_s = 1;
    uint64_t v = make_vocab(toks, 4, &def_s, 1, BG_DIALECT_XGRAMMAR);
    uint64_t g = bg_compile_json_schema(v, (const uint8_t *)"{\"type\":\"string\"}", 17, 0);
    uint64_t m = bg_matcher_new_ex(g, &ov_s, 1, 1, 0);
    uint32_t mask = 0;
    assert(bg_matcher_step(m, 2, &mask, 1) == BG_OK);
    assert((mask & (1u << 3)) != 0 && (mask & (1u << 1)) == 0);
    bg_matcher_free(m);
    bg_grammar_free(g);
    bg_vocab_free(v);

    const char *utoks[] = {"<eos>", "\"", "-", "\xe4\xb8\xad", "\xf0\x9f\x98\x81"};
    uint32_t us = 0;
    uint64_t vu = make_vocab(utoks, 5, &us, 1, BG_DIALECT_XGRAMMAR);
    const char *sc = "{\"type\":\"string\",\"pattern\":\"^[\xe4\xb8\x80-\xe9\xbe\xa5]+$\"}";
    uint64_t gc = bg_compile_json_schema(vu, (const uint8_t *)sc, strlen(sc), 0);
    uint64_t mc = bg_matcher_new(gc);
    assert(bg_matcher_accept_token(mc, 1) == 1);
    assert(bg_matcher_probe_token(mc, 2) == 0);
    assert(bg_matcher_probe_token(mc, 3) == 1);
    assert(bg_matcher_probe_token(mc, 4) == 0);
    bg_matcher_free(mc);
    bg_grammar_free(gc);
    bg_vocab_free(vu);
}

struct StopRaceArg {
    uint64_t gh;
    int use_override;
    uint32_t ov_stop;
    int ok;
};

static void *stop_race_fn(void *arg) {
    struct StopRaceArg *a = (struct StopRaceArg *)arg;
    (void)blood_thread_enter();
    a->ok = 1;
    for (int iter = 0; iter < 50; iter++) {
        uint64_t m = a->use_override
            ? bg_matcher_new_ex(a->gh, &a->ov_stop, 1, 1, 0)
            : bg_matcher_new(a->gh);
        if (!m) { a->ok = 0; break; }
        uint32_t mask = 0;
        if (bg_matcher_step(m, 2, &mask, 1) != BG_OK) { a->ok = 0; bg_matcher_free(m); break; }
        if (a->use_override) {
            if ((mask & (1u << 3)) == 0 || (mask & (1u << 1)) != 0) a->ok = 0;
        } else {
            if ((mask & (1u << 3)) != 0 || (mask & (1u << 1)) == 0) a->ok = 0;
        }
        bg_matcher_free(m);
        if (!a->ok) break;
    }
    blood_thread_leave();
    return NULL;
}

static void test_r2_capi_regressions(void) {
    /* Concurrent default-stop vs override-stop matchers sharing one grammar & L2 cache */
    const char *toks[] = {"a", "b", "\"", "<end>"};
    uint32_t def_s = 3;
    uint64_t v = make_vocab(toks, 4, &def_s, 1, BG_DIALECT_XGRAMMAR);
    assert(v != 0);
    uint64_t g = bg_compile_json_schema(v, (const uint8_t *)"{\"type\":\"string\"}", 17, 0);
    assert(g != 0);
    pthread_t th[8];
    struct StopRaceArg args[8];
    for (int i = 0; i < 8; i++) {
        args[i].gh = g;
        args[i].use_override = (i & 1);
        args[i].ov_stop = 1;
        args[i].ok = 0;
        assert(pthread_create(&th[i], NULL, stop_race_fn, &args[i]) == 0);
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(th[i], NULL);
        assert(args[i].ok == 1);
    }

    /* Out-of-range dialect_override returns BG_ERR_ARGS */
    int32_t err = 0;
    assert(bg_compile_json_schema_ex(v, (const uint8_t *)"{\"type\":\"string\"}", 17, 0, -2, &err, 1) == 0 && err == BG_ERR_ARGS);
    assert(bg_compile_json_schema_ex(v, (const uint8_t *)"{\"type\":\"string\"}", 17, 0, 3, &err, 1) == 0 && err == BG_ERR_ARGS);

    /* Indexed batch negative/OOB/duplicate row_indices & speculative short buffer preflight & stale rollback(0) */
    uint64_t m1 = bg_matcher_new(g);
    uint64_t m2 = bg_matcher_new(g);
    uint64_t hs[2] = {m1, m2};
    int32_t at[2] = {2, 2};
    uint32_t bm[2] = {0, 0};
    uint8_t fl[2] = {0, 0};
    int32_t r_neg[2] = {0, -1};
    int32_t r_oob[2] = {0, 2};
    int32_t r_dup[2] = {0, 0};
    assert(bg_accept_and_fill_batch_indexed(hs, 2, at, 2, r_neg, 2, bm, 2, 1, fl, 2) == BG_ERR_ARGS);
    assert(bg_accept_and_fill_batch_indexed(hs, 2, at, 2, r_oob, 2, bm, 2, 1, fl, 2) == BG_ERR_ARGS);
    assert(bg_accept_and_fill_batch_indexed(hs, 2, at, 2, r_dup, 2, bm, 2, 1, fl, 2) == BG_ERR_ARGS);
    int32_t drafts[2] = {0, 2};
    uint32_t dm_short[2] = {0, 0};
    uint32_t dm_ok[3] = {0, 0, 0};
    int32_t dv_short[1] = {0};
    int32_t dv_ok[2] = {0, 0};
    assert(bg_matcher_speculative_step(m1, 2, drafts, 2, dm_short, 2, dv_ok, 2) == BG_ERR_ARGS);
    assert(bg_matcher_speculative_step(m1, 2, drafts, 2, dm_ok, 3, dv_short, 1) == BG_ERR_ARGS);
    assert(bg_matcher_probe_token(m1, 0) == 0); /* still expects opening quote */

    bg_matcher_free(m1);
    bg_matcher_free(m2);
    assert(bg_matcher_rollback(m1, 0) == BG_ERR_HANDLE);

    bg_grammar_free(g);
    bg_vocab_free(v);

    /* triggered_tags any_text with excludes:[] and non-empty excludes, PatSeg, unsupported regex */
    uint64_t vb = make_byte_vocab(BG_DIALECT_XGRAMMAR);
    const char *tt_empty = "{\"type\":\"structural_tag\",\"format\":{\"type\":\"triggered_tags\",\"triggers\":[\"<t>\"],\"tags\":[{\"begin\":\"<t>\",\"content\":{\"type\":\"any_text\",\"excludes\":[]},\"end\":\"</t>\"}],\"stop_after_first\":true}}";
    uint64_t gtte = bg_compile_structural_tag(vb, (const uint8_t *)tt_empty, strlen(tt_empty), 0);
    assert(gtte != 0);
    uint64_t mtte = bg_matcher_new(gtte);
    assert(bg_matcher_accept_bytes(mtte, (const uint8_t *)"<t>ok</t>", 9) == 1);
    assert(bg_matcher_is_complete(mtte) == 1);
    assert(bg_matcher_accept_bytes(mtte, (const uint8_t *)"x", 1) == 0);
    bg_matcher_free(mtte);
    bg_grammar_free(gtte);

    const char *tt = "{\"type\":\"structural_tag\",\"format\":{\"type\":\"triggered_tags\",\"triggers\":[\"<t>\"],\"tags\":[{\"begin\":\"<t>\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"BAD\"]},\"end\":\"</t>\"}],\"stop_after_first\":true}}";
    uint64_t gtt = bg_compile_structural_tag(vb, (const uint8_t *)tt, strlen(tt), 0);
    assert(gtt != 0);
    uint64_t mtt = bg_matcher_new(gtt);
    assert(bg_matcher_accept_bytes(mtt, (const uint8_t *)"<t>BAD", 6) == 0);
    assert(bg_matcher_reset(mtt) == 0);
    assert(bg_matcher_accept_bytes(mtt, (const uint8_t *)"<t>ok</t>", 9) == 1);
    assert(bg_matcher_is_complete(mtt) == 1);
    assert(bg_matcher_accept_bytes(mtt, (const uint8_t *)"x", 1) == 0);
    bg_matcher_free(mtt);
    bg_grammar_free(gtt);

    const char *ps = "{\"type\":\"string\",\"pattern\":\"^[a]*[b]?[a]$\"}";
    uint64_t gps = bg_compile_json_schema(vb, (const uint8_t *)ps, strlen(ps), 0);
    assert(gps != 0);
    uint64_t mps = bg_matcher_new(gps);
    assert(bg_matcher_accept_bytes(mps, (const uint8_t *)"\"aa\"", 4) == 1);
    assert(bg_matcher_is_complete(mps) == 1);
    bg_matcher_free(mps);
    bg_grammar_free(gps);

    assert(bg_compile_regex(vb, (const uint8_t *)"^\\p{L}+$", 7, 0, &err, 1) == 0);
    assert(bg_compile_regex(vb, (const uint8_t *)"^[[:alpha:]]+$", 14, 0, &err, 1) == 0);

    const char *bad_pats[] = {
        "{\"type\":\"string\",\"pattern\":\"^[[:alpha:]]+$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[[.ch.]]$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[[=a=]]$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[\\\\d-a]$\"}",
        "{\"type\":\"string\",\"pattern\":\"^[\\\\w-z]$\"}",
    };
    for (size_t i = 0; i < sizeof(bad_pats) / sizeof(bad_pats[0]); i++) {
        assert(bg_compile_json_schema(vb, (const uint8_t *)bad_pats[i], strlen(bad_pats[i]), 0) == 0);
    }
    const char *ok_dash = "{\"type\":\"string\",\"pattern\":\"^[\\\\d-]+$\"}";
    uint64_t gdash = bg_compile_json_schema(vb, (const uint8_t *)ok_dash, strlen(ok_dash), 0);
    assert(gdash != 0);
    uint64_t mdash = bg_matcher_new(gdash);
    assert(bg_matcher_accept_bytes(mdash, (const uint8_t *)"\"1-9\"", 5) == 1);
    assert(bg_matcher_is_complete(mdash) == 1);
    bg_matcher_free(mdash);
    bg_grammar_free(gdash);
    bg_vocab_free(vb);
}

static void test_r3_capi_regressions(void) {
    /* Non-monotonic offsets fail cleanly without trapping */
    const uint32_t bad_off1[4] = {0, 3, 2, 4};
    const uint8_t dat4[4] = {'a', 'b', 'c', 'd'};
    const uint32_t stop = 0;
    assert(bg_vocab_new(bad_off1, 4, dat4, 4, &stop, 1, BG_DIALECT_XGRAMMAR) == 0);
    assert(bg_vocab_new_ex(bad_off1, 4, dat4, 4, &stop, 1, NULL, 0, 3, 0, BG_DIALECT_XGRAMMAR) == 0);
    assert(blood_cdylib_last_trap() == 0);
    const uint32_t bad_off2[3] = {0, 0xffffffffu, 0};
    assert(bg_vocab_new(bad_off2, 3, NULL, 0, &stop, 1, BG_DIALECT_XGRAMMAR) == 0);
    assert(blood_cdylib_last_trap() == 0);

    /* Fast Path 1b: nonaccepting 1-node exclusion trie ({"": false}) */
    const char *const toks[] = {"<eos>", "{", "}", ":", ",", "\"", "a\"", "a\":", "\":", "1"};
    const size_t n_tok = sizeof(toks) / sizeof(toks[0]);
    const char *s_excl = "{\"type\":\"object\",\"properties\":{\"\":false},\"additionalProperties\":true}";
    const uint32_t dialects[3] = {BG_DIALECT_XGRAMMAR, BG_DIALECT_LLGUIDANCE, BG_DIALECT_RFC8259};
    for (size_t di = 0; di < 3; di++) {
        uint64_t vh = make_vocab(toks, n_tok, &stop, 1, dialects[di]);
        assert(vh != 0);
        uint64_t gh = bg_compile_json_schema(vh, (const uint8_t *)s_excl, strlen(s_excl), BG_FLAG_ANY_WHITESPACE);
        assert(gh != 0);
        uint64_t mh = bg_matcher_new(gh);
        assert(mh != 0);
        assert(bg_matcher_accept_bytes(mh, (const uint8_t *)"{\"", 2) == 1);
        uint32_t mask = 0;
        assert(bg_matcher_fill_bitmask(mh, &mask, 1) == BG_OK);
        for (size_t t = 0; t < n_tok; t++) {
            int pr = bg_matcher_probe_token(mh, (int32_t)t);
            assert((pr == 1) == (((mask >> t) & 1u) != 0));
        }
        assert(((mask >> 5) & 1u) == 0); /* '"' rejected */
        assert(((mask >> 8) & 1u) == 0); /* '":' rejected */
        assert(((mask >> 6) & 1u) == 1); /* 'a"' accepted */
        bg_matcher_free(mh);
        bg_grammar_free(gh);
        bg_vocab_free(vh);
    }

    /* RFC8259 untyped allOf [{"minLength":0},{}] allows non-strings */
    uint64_t vb = make_byte_vocab(BG_DIALECT_RFC8259);
    assert(vb != 0);
    const char *s_ao = "{\"allOf\":[{\"minLength\":0},{}]}";
    int32_t err = 0;
    uint64_t gao = bg_compile_json_schema_ex(vb, (const uint8_t *)s_ao, strlen(s_ao), 0, -1, &err, 1);
    assert(gao != 0 && err == BG_OK);
    const char *const ok_vals[] = {"\"a\\tb\"", "123", "true", "null", "[]", "{}"};
    for (size_t i = 0; i < sizeof(ok_vals) / sizeof(ok_vals[0]); i++) {
        uint64_t mao = bg_matcher_new(gao);
        assert(mao != 0);
        assert(bg_matcher_accept_bytes(mao, (const uint8_t *)ok_vals[i], strlen(ok_vals[i])) == 1);
        assert(bg_matcher_is_complete(mao) == 1);
        bg_matcher_free(mao);
    }
    bg_grammar_free(gao);
    bg_vocab_free(vb);
}

static void test_r4_capi_regressions(void) {
    /* Vacuous allOf siblings compile without ERR_LIMIT across all 3 dialects */
    const uint32_t dialects[3] = {BG_DIALECT_XGRAMMAR, BG_DIALECT_LLGUIDANCE, BG_DIALECT_RFC8259};
    const char *s_vac = "{\"type\":\"string\",\"allOf\":[{}]}";
    const char *s_vac_nest = "{\"type\":\"string\",\"allOf\":[{\"allOf\":[{}]}]}";
    for (size_t di = 0; di < 3; di++) {
        uint64_t vb = make_byte_vocab(dialects[di]);
        assert(vb != 0);
        const char *schemas[2] = {s_vac, s_vac_nest};
        for (size_t si = 0; si < 2; si++) {
            int32_t err = 0;
            uint64_t g = bg_compile_json_schema_ex(vb, (const uint8_t *)schemas[si], strlen(schemas[si]), 0, -1, &err, 1);
            assert(g != 0 && err == BG_OK);
            uint64_t m = bg_matcher_new(g);
            assert(m != 0);
            assert(bg_matcher_accept_bytes(m, (const uint8_t *)"\"ok\"", 4) == 1);
            assert(bg_matcher_is_complete(m) == 1);
            assert(bg_matcher_reset(m) == BG_OK);
            assert(bg_matcher_accept_bytes(m, (const uint8_t *)"123", 3) == 0);
            bg_matcher_free(m);
            bg_grammar_free(g);
        }
        bg_vocab_free(vb);
    }

    /* Mixed/unparseable allOf and checked arithmetic overflows fail closed without trapping */
    uint64_t vr = make_byte_vocab(BG_DIALECT_RFC8259);
    assert(vr != 0);
    const char *const bad_schemas[] = {
        "{\"type\":\"integer\",\"allOf\":[{\"multipleOf\":4294967296},{\"multipleOf\":4294967297}]}",
        "{\"type\":\"integer\",\"minimum\":1e99999999999999999999}",
        "{\"type\":\"integer\",\"minimum\":99999999999999999999999999}",
        "{\"allOf\":[{\"minLength\":1},{\"minimum\":1e19}]}",
        "{\"allOf\":[{\"minLength\":1},{\"minimum\":0}]}",
        "{\"allOf\":[{\"minLength\":1},{\"required\":[\"a\"]}]}",
        "{\"allOf\":[{\"minimum\":1e19},{\"maximum\":2e19}]}",
        "{\"allOf\":[{\"minimum\":1e19},{}]}",
        "{\"minimum\":1e19}",
        "{\"type\":\"number\",\"minimum\":18446744073709551615}",
        "{\"allOf\":[{\"minimum\":18446744073709551615},{}]}",
        "{\"type\":\"number\",\"minimum\":10000000000000000000,\"multipleOf\":2}",
        "{\"$defs\":{\"W\":{\"$ref\":\"#/$defs/Missing\"}},\"allOf\":[{\"$ref\":\"#/$defs/W\",\"minLength\":2}]}",
        "{\"$defs\":{\"X\":1},\"anyOf\":[{\"allOf\":[{\"$ref\":\"#/$defs/X\"},{}]},{\"type\":\"string\"}]}",
        "{\"minimum\":1e19,\"exclusiveMinimum\":0}",
        "{\"anyOf\":[{\"allOf\":[{\"allOf\":[]}]},{\"type\":\"string\"}]}",
        "{\"anyOf\":[{\"allOf\":[{\"allOf\":1}]},{\"type\":\"string\"}]}",
        "{\"type\":\"integer\",\"multipleOf\":2,\"multipleOf\":0}",
        "{\"type\":\"number\",\"multipleOf\":2,\"multipleOf\":3}",
        "{\"type\":[\"integer\",\"string\"],\"minimum\":0,\"maximum\":1000000,\"multipleOf\":1000}",
        "{\"type\":\"integer\",\"minimum\":0,\"exclusiveMinimum\":true,\"exclusiveMinimum\":false}",
        "{\"type\":\"integer\",\"minimum\":0,\"exclusiveMinimum\":false,\"exclusiveMinimum\":true}",
        "{\"type\":\"integer\",\"maximum\":5,\"exclusiveMaximum\":true,\"exclusiveMaximum\":false}",
        "{\"type\":\"number\",\"minimum\":0,\"exclusiveMinimum\":true,\"exclusiveMinimum\":false}",
        "{\"oneOf\":[true],\"anyOf\":[]}",
        "{\"const\":1,\"allOf\":[]}",
        "{\"enum\":[1],\"oneOf\":[]}",
        "{\"allOf\":[{}],\"allOf\":[]}",
        "{\"allOf\":[{\"allOf\":[{}],\"allOf\":[]}]}",
        "{\"allOf\":[{\"allOf\":[{}],\"allOf\":[]},{\"type\":\"string\"}]}",
        "{\"allOf\":[{}],\"allOf\":[{\"type\":\"string\"}]}",
        "{\"allOf\":[{}],\"allOf\":[{}]}",
        "{\"oneOf\":[{\"type\":\"string\"}],\"oneOf\":[{\"type\":\"integer\"}]}",
        "{\"anyOf\":[{\"type\":\"string\"}],\"anyOf\":[{\"type\":\"integer\"}]}",
        "{\"allOf\":[{\"\\u0061llOf\":[{}],\"allOf\":[]}]}",
        "{\"allOf\":[{\"oneOf\":[]}]}",
        "{\"allOf\":[{\"allOf\":[{}],\"allOf\":[{}]}]}",
        "{\"anyOf\":[{\"allOf\":[{\"oneOf\":[]},{}]},{\"type\":\"string\"}]}",
        "{\"anyOf\":[{\"allOf\":[{\"anyOf\":1},{}]},{\"type\":\"string\"}]}",
        "{\"anyOf\":[{\"allOf\":[{\"allOf\":[false],\"allOf\":[]},{}]},{\"type\":\"string\"}]}",
        "{\"anyOf\":[{\"allOf\":[{\"oneOf\":[{\"type\":\"string\"}],\"oneOf\":[{\"type\":\"integer\"}]},{}]},{\"type\":\"string\"}]}",
        "{\"anyOf\":[{\"allOf\":[{\"anyOf\":[{\"type\":\"string\"}],\"anyOf\":[{\"type\":\"integer\"}]},{}]},{\"type\":\"string\"}]}",
        "{\"type\":\"integer\",\"not\":{\"allOf\":[{\"type\":\"string\"}],\"allOf\":[]}}",
        "{\"type\":\"integer\",\"not\":{\"oneOf\":[{\"type\":\"string\"}],\"oneOf\":[{\"type\":\"integer\"}]}}",
        "{\"type\":\"integer\",\"not\":{\"anyOf\":[{\"type\":\"string\"}],\"anyOf\":1}}",
        "{\"anyOf\":[{\"allOf\":[false,{\"allOf\":[{}],\"allOf\":[]}]},{\"type\":\"string\"}]}",
        "{\"allOf\":[false,{\"oneOf\":[]}]}",
        "{\"anyOf\":[{\"allOf\":[{\"allOf\":[false,{\"allOf\":[{}],\"allOf\":[]}]},{}]},{\"type\":\"string\"}]}",
        "{\"$defs\":{\"f\":false},\"anyOf\":[{\"allOf\":[{\"$ref\":\"#/$defs/f\",\"allOf\":[{}],\"allOf\":[]},{}]},{\"type\":\"string\"}]}",
        "{\"$defs\":{\"ok\":{},\"bad\":{\"allOf\":[{}],\"allOf\":[]}},\"allOf\":[{\"$ref\":\"#/$defs/ok\",\"$ref\":\"#/$defs/bad\"}]}",
        "{\"$defs\":{\"ok\":{},\"bad\":{\"allOf\":[{}],\"allOf\":[]}},\"allOf\":[{\"$ref\":\"#/$defs/ok\",\"$ref\":\"#/$defs/bad\"},{\"type\":\"string\"}]}",
        "{\"$defs\":{\"ok\":{},\"bad\":{\"allOf\":[{}],\"allOf\":[]}},\"$ref\":\"#/$defs/bad\",\"$ref\":\"#/$defs/ok\"}",
        "{\"$defs\":{\"s\":{\"type\":\"string\",\"const\":\"a\"}},\"oneOf\":[{\"$ref\":\"#/$defs/s\",\"allOf\":[{}],\"allOf\":[]},{\"type\":\"string\",\"const\":\"b\"}]}",
        "{\"$defs\":{\"s\":{\"type\":\"string\"}},\"not\":{\"$ref\":\"#/$defs/s\",\"allOf\":[{}],\"allOf\":[]}}",
        "{\"const\":1,\"allOf\":[{\"allOf\":[{}],\"allOf\":[]}]}",
        "{\"$defs\":{\"s\":{\"type\":\"string\"}},\"allOf\":[{\"\\u0024ref\":\"#/$defs/s\",\"$ref\":\"#/$defs/s\"}]}"
    };
    for (size_t i = 0; i < sizeof(bad_schemas) / sizeof(bad_schemas[0]); i++) {
        int32_t err = 0;
        uint64_t g = bg_compile_json_schema_ex(vr, (const uint8_t *)bad_schemas[i], strlen(bad_schemas[i]), 0, -1, &err, 1);
        assert(g == 0 && err == BG_ERR_UNSUPPORTED);
        assert(blood_cdylib_last_trap() == 0);
    }
    /* R5: cyclic allOf array merge hits BG_ERR_LIMIT, $ref siblings enforced, huge multipleOf:0.5 works */
    {
        const char *cyc = "{\"$defs\":{\"A\":{\"items\":{\"$ref\":\"#/$defs/A\"}}},\"allOf\":[{\"$ref\":\"#/$defs/A\"},{\"$ref\":\"#/$defs/A\"}]}";
        int32_t ce = 0;
        uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)cyc, strlen(cyc), 0, -1, &ce, 1);
        assert(gc == 0 && ce == BG_ERR_LIMIT && blood_cdylib_last_trap() == 0);

        const char *rsib = "{\"$defs\":{\"E\":{}},\"type\":\"string\",\"allOf\":[{\"$ref\":\"#/$defs/E\",\"minLength\":2}]}";
        int32_t re = 0;
        uint64_t gr = bg_compile_json_schema_ex(vr, (const uint8_t *)rsib, strlen(rsib), 0, -1, &re, 1);
        assert(gr != 0 && re == BG_OK);
        uint64_t mr1 = bg_matcher_new(gr);
        assert(bg_matcher_accept_bytes(mr1, (const uint8_t *)"\"a\"", 3) == 0);
        bg_matcher_free(mr1);
        uint64_t mr2 = bg_matcher_new(gr);
        assert(bg_matcher_accept_bytes(mr2, (const uint8_t *)"\"ab\"", 4) == 1);
        bg_matcher_free(mr2);
        bg_grammar_free(gr);

        const char *bigm = "{\"type\":\"number\",\"minimum\":0,\"maximum\":2000000000000000000,\"multipleOf\":0.5}";
        int32_t be = 0;
        uint64_t gb = bg_compile_json_schema_ex(vr, (const uint8_t *)bigm, strlen(bigm), 0, -1, &be, 1);
        assert(gb != 0 && be == BG_OK && blood_cdylib_last_trap() == 0);
        const char *um64 = "{\"type\":[\"integer\",\"string\"],\"minimum\":0,\"maximum\":1,\"multipleOf\":9223372036854775808}";
        int32_t ue = 0;
        uint64_t gu = bg_compile_json_schema_ex(vr, (const uint8_t *)um64, strlen(um64), 0, -1, &ue, 1);
        assert(gu != 0 && ue == BG_OK && blood_cdylib_last_trap() == 0);
        uint64_t mu = bg_matcher_new(gu);
        assert(bg_matcher_accept_bytes(mu, (const uint8_t *)"0", 1) == 1);
        bg_matcher_free(mu);
        bg_grammar_free(gu);

        const char *rc = "{\"$defs\":{\"S\":{\"type\":\"string\",\"maxLength\":4},\"W\":{\"$ref\":\"#/$defs/S\"}},\"allOf\":[{\"$ref\":\"#/$defs/W\",\"minLength\":2}]}";
        int32_t rce = 0;
        uint64_t grc = bg_compile_json_schema_ex(vr, (const uint8_t *)rc, strlen(rc), 0, -1, &rce, 1);
        assert(grc != 0 && rce == BG_OK);
        uint64_t mrc = bg_matcher_new(grc);
        assert(bg_matcher_accept_bytes(mrc, (const uint8_t *)"\"abcde\"", 7) == 0);
        bg_matcher_free(mrc);
        bg_grammar_free(grc);
        uint64_t mb1 = bg_matcher_new(gb);
        assert(bg_matcher_accept_bytes(mb1, (const uint8_t *)"1.5", 3) == 1);
        bg_matcher_free(mb1);
        uint64_t mb2 = bg_matcher_new(gb);
        assert(bg_matcher_accept_bytes(mb2, (const uint8_t *)"1.25", 4) == 0);
        bg_matcher_free(mb2);
        bg_grammar_free(gb);

        /* R8: identical duplicate boolean exclusiveMinimum remains accepted */
        const char *dtt = "{\"type\":\"integer\",\"minimum\":0,\"exclusiveMinimum\":true,\"exclusiveMinimum\":true}";
        int32_t de = 0;
        uint64_t gd = bg_compile_json_schema_ex(vr, (const uint8_t *)dtt, strlen(dtt), 0, -1, &de, 1);
        assert(gd != 0 && de == BG_OK && blood_cdylib_last_trap() == 0);
        uint64_t md1 = bg_matcher_new(gd);
        assert(bg_matcher_accept_bytes(md1, (const uint8_t *)"1", 1) == 1);
        bg_matcher_free(md1);
        uint64_t md0 = bg_matcher_new(gd);
        assert(bg_matcher_accept_bytes(md0, (const uint8_t *)"0", 1) == 0);
        bg_matcher_free(md0);
        bg_grammar_free(gd);

        /* R10: const and enum values containing allOf:[] are data, not subschemas */
        const char *const r10_ok[2] = {"{\"const\":{\"allOf\":[]}}", "{\"enum\":[{\"allOf\":[]}]}"};
        for (size_t ri = 0; ri < 2; ri++) {
            int32_t ke = 0;
            uint64_t gk = bg_compile_json_schema_ex(vr, (const uint8_t *)r10_ok[ri], strlen(r10_ok[ri]), BG_FLAG_ANY_WHITESPACE, -1, &ke, 1);
            assert(gk != 0 && ke == BG_OK && blood_cdylib_last_trap() == 0);
            uint64_t mk1 = bg_matcher_new(gk);
            assert(bg_matcher_accept_bytes(mk1, (const uint8_t *)"{\"allOf\":[]}", 12) == 1);
            assert(bg_matcher_is_complete(mk1) == 1);
            bg_matcher_free(mk1);
            uint64_t mk0 = bg_matcher_new(gk);
            assert(bg_matcher_accept_bytes(mk0, (const uint8_t *)"{}", 2) == 0);
            bg_matcher_free(mk0);
            bg_grammar_free(gk);
        }

        /* R11: malformed/over-deep qwen_xml_parameter and trailing-token string json_schema tags */
        const char *const r11_bad[6] = {
            "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\"{\\\"properties\\\":{\\\"a\\\":{\\\"type\\\":\\\"string\\\",\\\"allOf\\\":[]}},\\\"x\\\":\"}",
            "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\"{\\\"properties\\\":{\\\"a\\\":{\\\"const\\\":1,\\\"allOf\\\":[{\\\"allOf\\\":[{}],\\\"allOf\\\":[]}]}},\\\"x\\\":\"}",
            "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\"{\\\"allOf\\\":[],\\\"x\\\":\"}",
            "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\"{\"}",
            "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\"{\\\"properties\\\":{\\\"a\\\":{\\\"type\\\":\\\"string\\\"}}} trailing\"}",
            "{\"type\":\"json_schema\",\"json_schema\":\"{\\\"type\\\":\\\"string\\\"} trailing\"}"
        };
        for (size_t ri = 0; ri < 6; ri++) {
            uint64_t gt = bg_compile_structural_tag(vr, (const uint8_t *)r11_bad[ri], strlen(r11_bad[ri]), 0);
            assert(gt == 0 && bg_vocab_last_error(vr) == BG_ERR_INVALID && blood_cdylib_last_trap() == 0);
        }
        {
            const char *pre = "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\"{\\\"properties\\\":{\\\"a\\\":{\\\"type\\\":\\\"string\\\",\\\"allOf\\\":[]}},\\\"x\\\":";
            const char *suf = "}\"}";
            size_t plen = strlen(pre), slen = strlen(suf);
            char deep[512];
            assert(plen + 256u + slen < sizeof(deep));
            memcpy(deep, pre, plen);
            memset(deep + plen, '[', 128u);
            memset(deep + plen + 128u, ']', 128u);
            memcpy(deep + plen + 256u, suf, slen + 1u);
            uint64_t gt = bg_compile_structural_tag(vr, (const uint8_t *)deep, plen + 256u + slen, 0);
            assert(gt == 0 && bg_vocab_last_error(vr) == BG_ERR_INVALID && blood_cdylib_last_trap() == 0);
        }
        const char *r11_unsup = "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\"{\\\"properties\\\":{\\\"a\\\":{\\\"type\\\":\\\"string\\\",\\\"allOf\\\":[]}}}\"}";
        assert(bg_compile_structural_tag(vr, (const uint8_t *)r11_unsup, strlen(r11_unsup), 0) == 0);
        assert(bg_vocab_last_error(vr) == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        const char *const r11_ok[2] = {
            "{\"type\":\"qwen_xml_parameter\",\"json_schema\":\" {\\\"properties\\\":{\\\"a\\\":{\\\"type\\\":\\\"string\\\"}}} \"}",
            "{\"type\":\"json_schema\",\"json_schema\":\" {\\\"type\\\":\\\"string\\\"} \"}"
        };
        for (size_t ri = 0; ri < 2; ri++) {
            uint64_t gt = bg_compile_structural_tag(vr, (const uint8_t *)r11_ok[ri], strlen(r11_ok[ri]), 0);
            assert(gt != 0 && bg_vocab_last_error(vr) == BG_OK && blood_cdylib_last_trap() == 0);
            bg_grammar_free(gt);
        }

        /* R12: bounded schema_possible_types (cyclic combinator refs) and isolated embedded $ref caches */
        const char *const r12_cyc[3] = {
            "{\"not\":{\"allOf\":[{\"$ref\":\"#/not\"}]}}",
            "{\"not\":{\"oneOf\":[{\"$ref\":\"#/not\"}]}}",
            "{\"not\":{\"anyOf\":[{\"$ref\":\"#/not\"}]}}"
        };
        for (size_t ri = 0; ri < 3; ri++) {
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r12_cyc[ri], strlen(r12_cyc[ri]), 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            const char *cyc_ao = "{\"allOf\":[{\"$ref\":\"#/allOf/0\"}]}";
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)cyc_ao, strlen(cyc_ao), 0, -1, &ce, 1);
            assert(gc != 0 && ce == BG_OK && bg_matcher_new(gc) == 0 && blood_cdylib_last_trap() == 0);
            bg_grammar_free(gc);
        }
        const struct { const char *tag; const char *ok1; const char *ok2; const char *bad1; const char *bad2; } r12_iso[4] = {
            {
                "{\"type\":\"sequence\",\"elements\":[{\"type\":\"json_schema\",\"json_schema\":{\"$ref\":\"#/$defs/x\",\"$defs\":{\"x\":{\"const\":\"a\"}}}},{\"type\":\"json_schema\",\"json_schema\":{\"$ref\":\"#/$defs/x\",\"$defs\":{\"x\":{\"const\":\"b\"}}}}]}",
                "\"a\"\"b\"", NULL, "\"b\"\"b\"", "\"a\"\"a\""
            },
            {
                "{\"type\":\"sequence\",\"elements\":[{\"type\":\"json_schema\",\"json_schema\":\"{\\\"$ref\\\":\\\"#/$defs/x\\\",\\\"$defs\\\":{\\\"x\\\":{\\\"const\\\":\\\"a\\\"}}}\"},{\"type\":\"json_schema\",\"json_schema\":\"{\\\"$ref\\\":\\\"#/$defs/x\\\",\\\"$defs\\\":{\\\"x\\\":{\\\"const\\\":\\\"b\\\"}}}\"}]}",
                "\"a\"\"b\"", NULL, "\"b\"\"b\"", "\"a\"\"a\""
            },
            {
                "{\"type\":\"or\",\"elements\":[{\"type\":\"json_schema\",\"json_schema\":{\"$ref\":\"#/$defs/x\",\"$defs\":{\"x\":{\"const\":\"a\"}}}},{\"type\":\"json_schema\",\"json_schema\":{\"$ref\":\"#/$defs/x\",\"$defs\":{\"x\":{\"const\":\"b\"}}}}]}",
                "\"a\"", "\"b\"", "\"c\"", NULL
            },
            {
                "{\"type\":\"sequence\",\"elements\":[{\"type\":\"qwen_xml_parameter\",\"json_schema\":{\"properties\":{\"p\":{\"$ref\":\"#/$defs/x\"}},\"$defs\":{\"x\":{\"const\":1}}}},{\"type\":\"qwen_xml_parameter\",\"json_schema\":{\"properties\":{\"p\":{\"$ref\":\"#/$defs/x\"}},\"$defs\":{\"x\":{\"const\":2}}}}]}",
                "<p>1</p>\n<p>2</p>\n", NULL, "<p>2</p>\n<p>2</p>\n", "<p>1</p>\n<p>1</p>\n"
            }
        };
        for (size_t ri = 0; ri < 4; ri++) {
            uint64_t gt = bg_compile_structural_tag(vr, (const uint8_t *)r12_iso[ri].tag, strlen(r12_iso[ri].tag), 0);
            assert(gt != 0 && bg_vocab_last_error(vr) == BG_OK && blood_cdylib_last_trap() == 0);
            const char *oks[2] = {r12_iso[ri].ok1, r12_iso[ri].ok2};
            for (size_t oi = 0; oi < 2; oi++) {
                if (!oks[oi]) continue;
                uint64_t mt = bg_matcher_new(gt);
                assert(mt != 0 && blood_cdylib_last_trap() == 0);
                assert(bg_matcher_accept_bytes(mt, (const uint8_t *)oks[oi], strlen(oks[oi])) == 1);
                assert(bg_matcher_is_complete(mt) == 1);
                assert(bg_matcher_accept_token(mt, 0) == 1);
                assert(bg_matcher_is_terminated(mt) == 1 && blood_cdylib_last_trap() == 0);
                bg_matcher_free(mt);
            }
            const char *bads[2] = {r12_iso[ri].bad1, r12_iso[ri].bad2};
            for (size_t bi = 0; bi < 2; bi++) {
                if (!bads[bi]) continue;
                uint64_t mt = bg_matcher_new(gt);
                assert(mt != 0 && blood_cdylib_last_trap() == 0);
                assert(bg_matcher_accept_bytes(mt, (const uint8_t *)bads[bi], strlen(bads[bi])) == 0);
                assert(bg_matcher_is_terminated(mt) == 0 && blood_cdylib_last_trap() == 0);
                bg_matcher_free(mt);
            }
            bg_grammar_free(gt);
        }

        /* R13: scalar_schemas_disjoint requires TY_BIT_INT on both sides */
        const char *const r13_bad[2] = {
            "{\"oneOf\":[{\"type\":\"object\",\"required\":[\"x\"],\"properties\":{\"x\":{\"minimum\":10,\"type\":[\"string\",\"integer\"]}}},{\"type\":\"object\",\"required\":[\"x\"],\"properties\":{\"x\":{\"maximum\":5,\"type\":[\"string\",\"integer\"]}}}]}",
            "{\"oneOf\":[{\"type\":\"array\",\"items\":{\"type\":\"number\",\"minimum\":1.2}},{\"type\":\"array\",\"items\":{\"type\":\"number\",\"maximum\":1.5}}]}"
        };
        for (size_t ri = 0; ri < 2; ri++) {
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r13_bad[ri], strlen(r13_bad[ri]), 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            char w31[512];
            size_t wp = 0;
            for (int k = 0; k < 31; k++) { memcpy(w31 + wp, "{\"anyOf\":[", 10); wp += 10; }
            memcpy(w31 + wp, "{\"type\":\"string\"}", 17); wp += 17;
            for (int k = 0; k < 31; k++) { memcpy(w31 + wp, "]}", 2); wp += 2; }
            w31[wp] = '\0';
            char r13_depth[1280];
            int rn = snprintf(r13_depth, sizeof(r13_depth),
                "{\"oneOf\":[{\"type\":\"array\",\"items\":{\"minimum\":10,\"anyOf\":[%s]}},{\"type\":\"array\",\"items\":{\"maximum\":5,\"anyOf\":[%s]}}]}",
                w31, w31);
            assert(rn > 0 && (size_t)rn < sizeof(r13_depth));
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r13_depth, (size_t)rn, 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            const char *r13_ok = "{\"oneOf\":[{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":10}},{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"maximum\":5}}]}";
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r13_ok, strlen(r13_ok), 0, -1, &ce, 1);
            assert(gc != 0 && ce == BG_OK && blood_cdylib_last_trap() == 0);
            bg_grammar_free(gc);
        }

        /* R14: scalar_schemas_disjoint requires TY_BIT_STR on both sides */
        {
            char w31[512];
            size_t wp = 0;
            for (int k = 0; k < 31; k++) { memcpy(w31 + wp, "{\"anyOf\":[", 10); wp += 10; }
            memcpy(w31 + wp, "{\"type\":\"integer\"}", 18); wp += 18;
            for (int k = 0; k < 31; k++) { memcpy(w31 + wp, "]}", 2); wp += 2; }
            w31[wp] = '\0';
            char r14_depth[1280];
            int rn = snprintf(r14_depth, sizeof(r14_depth),
                "{\"oneOf\":[{\"type\":\"array\",\"items\":{\"const\":\"foo\",\"not\":{\"type\":\"null\"},\"anyOf\":[%s]}},{\"type\":\"array\",\"items\":{\"const\":\"bar\",\"not\":{\"type\":\"null\"},\"anyOf\":[%s]}}]}",
                w31, w31);
            assert(rn > 0 && (size_t)rn < sizeof(r14_depth));
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r14_depth, (size_t)rn, 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
            char r14_obj[1280];
            int ro = snprintf(r14_obj, sizeof(r14_obj),
                "{\"oneOf\":[{\"type\":\"object\",\"required\":[\"x\"],\"properties\":{\"x\":{\"const\":\"foo\",\"not\":{\"type\":\"null\"},\"anyOf\":[%s]}}},{\"type\":\"object\",\"required\":[\"x\"],\"properties\":{\"x\":{\"const\":\"bar\",\"not\":{\"type\":\"null\"},\"anyOf\":[%s]}}}]}",
                w31, w31);
            assert(ro > 0 && (size_t)ro < sizeof(r14_obj));
            int32_t coe = 0;
            uint64_t go = bg_compile_json_schema_ex(vr, (const uint8_t *)r14_obj, (size_t)ro, 0, -1, &coe, 1);
            assert(go == 0 && coe == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            const char *r14_cyc = "{\"$defs\":{\"d0\":{\"anyOf\":[{\"type\":\"integer\"},{\"$ref\":\"#/$defs/d0\"}]}},\"oneOf\":[{\"type\":\"array\",\"items\":{\"enum\":[\"foo\"],\"not\":{\"type\":\"null\"},\"anyOf\":[{\"$ref\":\"#/$defs/d0\"}]}},{\"type\":\"array\",\"items\":{\"enum\":[\"bar\"],\"not\":{\"type\":\"null\"},\"anyOf\":[{\"$ref\":\"#/$defs/d0\"}]}}]}";
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r14_cyc, strlen(r14_cyc), 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            const char *r14_ok = "{\"oneOf\":[{\"type\":\"array\",\"items\":{\"const\":\"foo\"}},{\"type\":\"array\",\"items\":{\"const\":\"bar\"}}]}";
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r14_ok, strlen(r14_ok), 0, -1, &ce, 1);
            assert(gc != 0 && ce == BG_OK && blood_cdylib_last_trap() == 0);
            bg_grammar_free(gc);
        }

        /* R15: compile_not_schema requires DFA before entering string-only specialization */
        {
            char w31[512];
            size_t wp = 0;
            for (int k = 0; k < 31; k++) { memcpy(w31 + wp, "{\"anyOf\":[", 10); wp += 10; }
            memcpy(w31 + wp, "{\"type\":\"integer\"}", 18); wp += 18;
            for (int k = 0; k < 31; k++) { memcpy(w31 + wp, "]}", 2); wp += 2; }
            w31[wp] = '\0';
            char r15_depth[1024];
            int rn = snprintf(r15_depth, sizeof(r15_depth),
                "{\"type\":\"boolean\",\"not\":{\"allOf\":[{\"type\":\"string\"},%s]}}",
                w31);
            assert(rn > 0 && (size_t)rn < sizeof(r15_depth));
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r15_depth, (size_t)rn, 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            char r15_dag[2048];
            size_t dp = 0;
            int dn = snprintf(r15_dag, sizeof(r15_dag), "{\"$defs\":{");
            assert(dn > 0 && (size_t)dn < sizeof(r15_dag));
            dp = (size_t)dn;
            for (int i = 0; i < 13; i++) {
                int k = 0;
                if (i < 12) {
                    k = snprintf(r15_dag + dp, sizeof(r15_dag) - dp,
                        "%s\"d%d\":{\"anyOf\":[{\"$ref\":\"#/$defs/d%d\"},{\"$ref\":\"#/$defs/d%d\"}]}",
                        i > 0 ? "," : "", i, i + 1, i + 1);
                } else {
                    k = snprintf(r15_dag + dp, sizeof(r15_dag) - dp,
                        ",\"d%d\":{\"type\":\"integer\"}", i);
                }
                assert(k > 0 && (size_t)k < sizeof(r15_dag) - dp);
                dp += (size_t)k;
            }
            int dt = snprintf(r15_dag + dp, sizeof(r15_dag) - dp,
                "},\"type\":\"boolean\",\"not\":{\"allOf\":[{\"type\":\"string\"},{\"$ref\":\"#/$defs/d0\"}]}}");
            assert(dt > 0 && (size_t)dt < sizeof(r15_dag) - dp);
            dp += (size_t)dt;
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r15_dag, dp, 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            const char *r15_cyc = "{\"$defs\":{\"d0\":{\"anyOf\":[{\"type\":\"integer\"},{\"$ref\":\"#/$defs/d0\"}]}},\"type\":\"boolean\",\"not\":{\"allOf\":[{\"type\":\"string\"},{\"$ref\":\"#/$defs/d0\"}]}}";
            int32_t ce = 0;
            uint64_t gc = bg_compile_json_schema_ex(vr, (const uint8_t *)r15_cyc, strlen(r15_cyc), 0, -1, &ce, 1);
            assert(gc == 0 && ce == BG_ERR_UNSUPPORTED && blood_cdylib_last_trap() == 0);
        }
        {
            const char *r15_ok1 = "{\"type\":\"boolean\",\"not\":{\"type\":\"string\"}}";
            int32_t ce1 = 0;
            uint64_t g1 = bg_compile_json_schema_ex(vr, (const uint8_t *)r15_ok1, strlen(r15_ok1), 0, -1, &ce1, 1);
            assert(g1 != 0 && ce1 == BG_OK && blood_cdylib_last_trap() == 0);
            bg_grammar_free(g1);
            const char *r15_ok2 = "{\"type\":\"string\",\"not\":{\"const\":\"bad\"}}";
            int32_t ce2 = 0;
            uint64_t g2 = bg_compile_json_schema_ex(vr, (const uint8_t *)r15_ok2, strlen(r15_ok2), 0, -1, &ce2, 1);
            assert(g2 != 0 && ce2 == BG_OK && blood_cdylib_last_trap() == 0);
            bg_grammar_free(g2);
        }
    }

    /* Full 256-entry forked rollback via bg_matcher_step and bg_accept_and_fill_batch */
    const char *const ftoks[] = {"<eos>", "a", "b", "c", "d"};
    const uint32_t fstop = 0;
    uint64_t vf = make_vocab(ftoks, 5, &fstop, 1, BG_DIALECT_XGRAMMAR);
    assert(vf != 0);
    const char *ebnf = "root ::= (\"a\" | \"a\" \"b\" | \"c\")* \"d\"";
    int32_t err = 0;
    uint64_t gf = bg_compile_ebnf_ex(vf, (const uint8_t *)ebnf, strlen(ebnf), (const uint8_t *)"root", 4, &err, 1);
    assert(gf != 0 && err == BG_OK && bg_grammar_has_forks(gf) == 1);
    uint64_t mf = bg_matcher_new(gf);
    assert(mf != 0);
    uint32_t mask = 0;
    assert(bg_matcher_step(mf, 3, &mask, 1) == BG_OK); /* 'c' */
    for (uint32_t i = 1; i < BG_HIST_CAP; i++) {
        int32_t tok = (i & 1u) ? 1 : 2; /* 'a', 'b' alternating */
        if (i == BG_HIST_CAP - 1u) {
            uint64_t hs[1] = {mf};
            int32_t ts[1] = {tok};
            assert(bg_accept_and_fill_batch(hs, 1, ts, 1, &mask, 1, 1) == BG_OK);
        } else {
            assert(bg_matcher_step(mf, tok, &mask, 1) == BG_OK);
        }
    }
    assert(bg_matcher_rollback(mf, BG_HIST_CAP) == BG_OK);
    assert(bg_matcher_probe_token(mf, 4) == 1); /* 'd' accepted again */
    assert(bg_matcher_probe_token(mf, 2) == 0); /* 'b' rejected at start */
    bg_matcher_free(mf);
    bg_grammar_free(gf);
    bg_vocab_free(vf);
    bg_vocab_free(vr);
}

static void test_w2_verify_draft(void) {
    const char *const toks[] = {"<eos>", "a", "b", "c", "d"};
    const uint32_t stop = 0;
    uint64_t vh = make_vocab(toks, 5, &stop, 1, BG_DIALECT_XGRAMMAR);
    assert(vh != 0);

    int32_t err = 0;
    const char *rx = "^(a|b)*c$";
    uint64_t gd = bg_compile_regex(vh, (const uint8_t *)rx, strlen(rx), 0, &err, 1);
    assert(gd != 0 && err == BG_OK);
    uint64_t md = bg_matcher_new(gd);
    assert(md != 0);

    const uint32_t sentinel = 0x55aa1234u;
    uint32_t mask = sentinel;
    int32_t acc = -9;

    assert(bg_matcher_verify_draft(md, NULL, 0, NULL, 0, NULL, 0) == BG_ERR_ARGS);
    assert(bg_matcher_verify_draft(0, NULL, 0, &mask, 1, &acc, 1) == BG_ERR_HANDLE);
    assert(mask == sentinel && acc == -9);

    assert(bg_matcher_verify_draft(md, NULL, 0, NULL, 0, &acc, 1) == BG_OK && acc == 0);
    assert(bg_matcher_verify_draft(md, NULL, 0, &mask, 1, &acc, 1) == BG_OK && acc == 0);
    uint32_t ref_mask = 0;
    assert(bg_matcher_fill_bitmask(md, &ref_mask, 1) == BG_OK && mask == ref_mask);

    const int32_t d1[] = {1, 2, 1, 3, 4};
    assert(bg_matcher_verify_draft(md, d1, 5, &mask, 1, &acc, 1) == BG_OK && acc == 4);
    assert(bg_matcher_is_complete(md) == 1 && mask == 1u);
    assert(bg_matcher_rollback(md, 4) == BG_OK);
    assert(bg_matcher_probe_token(md, 1) == 1 && bg_matcher_probe_token(md, 0) == 0);

    const int32_t d0[] = {4, 1};
    assert(bg_matcher_verify_draft(md, d0, 2, NULL, 0, &acc, 1) == BG_OK && acc == 0);

    int32_t d270[270];
    for (int i = 0; i < 270; i++) d270[i] = (i & 1) ? 2 : 1;
    assert(bg_matcher_verify_draft(md, d270, 270, &mask, 1, &acc, 1) == BG_OK && acc == 270);
    assert(bg_matcher_rollback(md, BG_HIST_CAP) == BG_OK);
    assert(bg_matcher_rollback(md, 1) == BG_ERR_ARGS);
    assert(bg_matcher_probe_token(md, 3) == 1);

    const char *ebnf = "root ::= (\"a\" | \"a\" \"b\" | \"c\")* \"d\"";
    uint64_t gf = bg_compile_ebnf_ex(vh, (const uint8_t *)ebnf, strlen(ebnf),
                                     (const uint8_t *)"root", 4, &err, 1);
    assert(gf != 0 && err == BG_OK && bg_grammar_has_forks(gf) == 1);
    uint64_t mf = bg_matcher_new(gf);
    uint64_t mr = bg_matcher_new(gf);
    assert(mf != 0 && mr != 0);
    const int32_t df[] = {1, 2, 3, 1, 2, 2};
    assert(bg_matcher_verify_draft(mf, df, 6, &mask, 1, &acc, 1) == BG_OK && acc == 5);
    for (int i = 0; i < 5; i++) assert(bg_matcher_accept_token(mr, df[i]) == 1);
    assert(bg_matcher_fill_bitmask(mr, &ref_mask, 1) == BG_OK && mask == ref_mask);
    assert(bg_matcher_rollback(mf, 5) == BG_OK);
    assert(bg_matcher_probe_token(mf, 4) == 1 && bg_matcher_probe_token(mf, 2) == 0);

    bg_matcher_free(mr);
    bg_matcher_free(mf);
    bg_grammar_free(gf);
    bg_matcher_free(md);
    bg_grammar_free(gd);
    bg_vocab_free(vh);

    uint64_t vb = make_byte_vocab(BG_DIALECT_XGRAMMAR);
    assert(vb != 0 && bg_vocab_mask_words(vb) == 9);
    const char *s = "{\"type\":\"boolean\"}";
    uint64_t gb = bg_compile_json_schema_ex(vb, (const uint8_t *)s, strlen(s), 0, -1, &err, 1);
    assert(gb != 0);
    uint64_t mb = bg_matcher_new(gb);
    uint32_t short_m[4] = {sentinel, sentinel, sentinel, sentinel};
    acc = -7;
    assert(bg_matcher_verify_draft(mb, NULL, 0, short_m, 4, &acc, 1) == BG_ERR_ARGS);
    assert(short_m[0] == sentinel && acc == -7);
    bg_matcher_free(mb);
    bg_grammar_free(gb);
    bg_vocab_free(vb);
    assert(blood_cdylib_last_trap() == 0);
}

static void test_w2_verify_draft_r2(void) {
    const char *const toks[] = {"<eos>", "a", "b", "c", "d"};
    const uint32_t stop = 0;
    const uint32_t sent = 0x5a5a5a5au;
    uint64_t vh = make_vocab(toks, 5, &stop, 1, BG_DIALECT_XGRAMMAR);
    assert(vh != 0);

    int32_t err = 0;
    const char *rx = "^(a|b)*c$";
    uint64_t gd = bg_compile_regex(vh, (const uint8_t *)rx, strlen(rx), 0, &err, 1);
    assert(gd != 0 && err == BG_OK);
    const char *rx_abc = "^abc$";
    uint64_t g_abc = bg_compile_regex(vh, (const uint8_t *)rx_abc, strlen(rx_abc), 0, &err, 1);
    assert(g_abc != 0 && err == BG_OK);
    uint64_t md = bg_matcher_new(gd);
    uint64_t m_abc = bg_matcher_new(g_abc);
    assert(md != 0 && m_abc != 0);

    uint32_t mask = sent;
    uint32_t ref_mask = 0;
    int32_t acc = -19;

    /* out_accepted_count_len == 0 is validated before matcher_h handle lookup */
    assert(bg_matcher_verify_draft(0, NULL, 0, NULL, 0, NULL, 0) == BG_ERR_ARGS);
    assert(bg_matcher_verify_draft(vh, NULL, 0, NULL, 0, NULL, 0) == BG_ERR_ARGS);

    /* (c) wrong-type handles (vocab, grammar) and freed matcher handle -> BG_ERR_HANDLE */
    uint64_t m_freed = bg_matcher_new(gd);
    assert(m_freed != 0);
    bg_matcher_free(m_freed);
    const uint64_t bad_hs[3] = {vh, gd, m_freed};
    for (size_t i = 0; i < 3; i++) {
        mask = sent;
        acc = -19;
        assert(bg_matcher_verify_draft(bad_hs[i], NULL, 0, &mask, 1, &acc, 1) == BG_ERR_HANDLE);
        assert(mask == sent && acc == -19);
    }

    /* (a) negative (-1, -42) and OOB (>= n_tokens) draft tokens terminate prefix cleanly */
    const int32_t d_neg[] = {1, BG_NO_TOKEN, 2, 3};
    assert(bg_matcher_verify_draft(m_abc, d_neg, 4, &mask, 1, &acc, 1) == BG_OK && acc == 1);
    assert(bg_matcher_fill_bitmask(m_abc, &ref_mask, 1) == BG_OK && mask == ref_mask);
    assert(mask == (1u << 2)); /* only 'b' allowed; '-1' stopped prefix, did not skip */
    assert(bg_matcher_rollback(m_abc, 1) == BG_OK);
    assert(bg_matcher_rollback(m_abc, 1) == BG_ERR_ARGS);

    const int32_t d_oob[] = {1, 2, 5, 3}; /* n_tokens == 5 */
    assert(bg_matcher_verify_draft(m_abc, d_oob, 4, &mask, 1, &acc, 1) == BG_OK && acc == 2);
    assert(bg_matcher_fill_bitmask(m_abc, &ref_mask, 1) == BG_OK && mask == ref_mask);
    assert(mask == (1u << 3)); /* only 'c' allowed */
    assert(bg_matcher_rollback(m_abc, 2) == BG_OK);
    assert(bg_matcher_rollback(m_abc, 1) == BG_ERR_ARGS);

    const int32_t d_neg0[] = {-42, 1};
    assert(bg_matcher_verify_draft(m_abc, d_neg0, 2, &mask, 1, &acc, 1) == BG_OK && acc == 0);
    assert(mask == (1u << 1));
    const int32_t d_big[] = {999999, 1};
    assert(bg_matcher_verify_draft(m_abc, d_big, 2, &mask, 1, &acc, 1) == BG_OK && acc == 0);
    assert(mask == (1u << 1));
    assert(bg_matcher_rollback(m_abc, 1) == BG_ERR_ARGS);

    /* (b) already-terminated matcher -> accepted == 0, state & mask unchanged */
    assert(bg_matcher_accept_token(md, 3) == 1); /* 'c' */
    assert(bg_matcher_accept_token(md, 0) == 1); /* '<eos>' */
    assert(bg_matcher_is_terminated(md) == 1);
    assert(bg_matcher_fill_bitmask(md, &ref_mask, 1) == BG_OK);
    const int32_t d_ab[] = {1, 2};
    mask = sent;
    acc = -7;
    assert(bg_matcher_verify_draft(md, d_ab, 2, &mask, 1, &acc, 1) == BG_OK && acc == 0);
    assert(bg_matcher_is_terminated(md) == 1 && mask == ref_mask);
    assert(bg_matcher_verify_draft(md, NULL, 0, NULL, 0, &acc, 1) == BG_OK && acc == 0);
    assert(bg_matcher_is_terminated(md) == 1);
    assert(bg_matcher_rollback(md, 1) == BG_OK && bg_matcher_is_terminated(md) == 0);
    assert(bg_matcher_reset(md) == BG_OK);

    /* (d) (non_null, 0) out_bitmask skips fill and leaves sentinel untouched */
    mask = sent;
    acc = -7;
    assert(bg_matcher_verify_draft(md, d_ab, 2, &mask, 0, &acc, 1) == BG_OK && acc == 2);
    assert(mask == sent);
    assert(bg_matcher_rollback(md, 2) == BG_OK);

    /* (e) (NULL, >0) cdylib slice ABI trap returns 0 with blood_cdylib_last_trap() == 1 */
    mask = sent;
    acc = -11;
    assert(bg_matcher_verify_draft(md, NULL, 1, &mask, 1, &acc, 1) == 0);
    assert(blood_cdylib_last_trap() == 1 && mask == sent && acc == -11);
    assert(bg_matcher_verify_draft(md, d_ab, 2, NULL, 1, &acc, 1) == 0);
    assert(blood_cdylib_last_trap() == 1 && acc == -11);
    assert(bg_matcher_verify_draft(md, d_ab, 2, &mask, 1, NULL, 1) == 0);
    assert(blood_cdylib_last_trap() == 1 && mask == sent);
    /* Subsequent valid call clears trap flag and sees matcher untouched */
    assert(bg_matcher_verify_draft(md, NULL, 0, &mask, 1, &acc, 1) == BG_OK && acc == 0);
    assert(blood_cdylib_last_trap() == 0 && bg_matcher_rollback(md, 1) == BG_ERR_ARGS);

    /* (g) & (h) non-repeating 280-step sequence: det & forked wraparound + exact rollback order */
    enum { SEQ_N = 280, PRE_N = 20 };
    int32_t seq[SEQ_N];
    char rx_seq[SEQ_N + 3];
    char ebnf_seq[SEQ_N * 4 + 64];
    rx_seq[0] = '^';
    size_t ep = 0;
    ep += (size_t)snprintf(ebnf_seq + ep, sizeof(ebnf_seq) - ep, "root ::= body | body \"c\"\nbody ::=");
    for (int i = 0; i < SEQ_N; i++) {
        int bit = (int)((((uint32_t)i * 2654435761u) >> 24) & 1u);
        seq[i] = bit ? 2 : 1;
        char ch = bit ? 'b' : 'a';
        rx_seq[1 + i] = ch;
        ep += (size_t)snprintf(ebnf_seq + ep, sizeof(ebnf_seq) - ep, " \"%c\"", ch);
    }
    int diff8 = 0;
    for (int i = 8; i < SEQ_N; i++) {
        if (seq[i] != seq[i - 8]) diff8++;
    }
    assert(diff8 > 0);
    rx_seq[1 + SEQ_N] = '$';
    rx_seq[2 + SEQ_N] = '\0';

    uint64_t gd_seq = bg_compile_regex(vh, (const uint8_t *)rx_seq, strlen(rx_seq), 0, &err, 1);
    assert(gd_seq != 0 && err == BG_OK && bg_grammar_has_forks(gd_seq) == 0);
    uint64_t gf_seq = bg_compile_ebnf_ex(vh, (const uint8_t *)ebnf_seq, ep,
                                         (const uint8_t *)"root", 4, &err, 1);
    assert(gf_seq != 0 && err == BG_OK && bg_grammar_has_forks(gf_seq) == 1);

    const uint64_t seq_gs[2] = {gd_seq, gf_seq};
    for (int gi = 0; gi < 2; gi++) {
        /* Case 1: pre-existing hist_len = 20, then single draft of 260 (> BG_HIST_CAP) */
        uint64_t ms = bg_matcher_new(seq_gs[gi]);
        assert(ms != 0);
        for (int i = 0; i < PRE_N; i++) assert(bg_matcher_accept_token(ms, seq[i]) == 1);
        assert(bg_matcher_verify_draft(ms, seq + PRE_N, SEQ_N - PRE_N, &mask, 1, &acc, 1) == BG_OK);
        assert(acc == SEQ_N - PRE_N && bg_matcher_is_complete(ms) == 1);
        for (int s = 1; s <= (int)BG_HIST_CAP; s++) {
            int pos = SEQ_N - s;
            int32_t want = seq[pos];
            int32_t other = (want == 1) ? 2 : 1;
            assert(bg_matcher_rollback(ms, 1) == BG_OK);
            assert(bg_matcher_probe_token(ms, want) == 1);
            assert(bg_matcher_probe_token(ms, other) == 0);
            assert(bg_matcher_is_complete(ms) == 0);
        }
        assert(bg_matcher_rollback(ms, 1) == BG_ERR_ARGS);

        /* Case 2: pre-existing hist_len = 200, then draft of 80 (< BG_HIST_CAP) wrapping ring */
        assert(bg_matcher_reset(ms) == BG_OK);
        assert(bg_matcher_verify_draft(ms, seq, 200, NULL, 0, &acc, 1) == BG_OK && acc == 200);
        assert(bg_matcher_verify_draft(ms, seq + 200, SEQ_N - 200, NULL, 0, &acc, 1) == BG_OK);
        assert(acc == SEQ_N - 200);
        for (int s = 1; s <= (int)BG_HIST_CAP; s++) {
            int pos = SEQ_N - s;
            int32_t want = seq[pos];
            int32_t other = (want == 1) ? 2 : 1;
            assert(bg_matcher_rollback(ms, 1) == BG_OK);
            assert(bg_matcher_probe_token(ms, want) == 1);
            assert(bg_matcher_probe_token(ms, other) == 0);
        }
        assert(bg_matcher_rollback(ms, 1) == BG_ERR_ARGS);
        bg_matcher_free(ms);
    }

    bg_grammar_free(gf_seq);
    bg_grammar_free(gd_seq);
    bg_matcher_free(m_abc);
    bg_matcher_free(md);
    bg_grammar_free(g_abc);
    bg_grammar_free(gd);
    bg_vocab_free(vh);

    /* (f) mid-draft BG_ERR_LIMIT via C ABI (deterministic depth limit & forked state limit) */
    uint64_t vb = make_byte_vocab(BG_DIALECT_XGRAMMAR);
    assert(vb != 0 && bg_vocab_mask_words(vb) == 9);
    const int32_t tok_lb = 1 + '[';
    const int32_t tok_rb = 1 + ']';
    const int32_t d_lb3[3] = {tok_lb, tok_lb, tok_lb};

    const char *s_arr = "{\"type\":\"array\"}";
    uint64_t g_arr = bg_compile_json_schema(vb, (const uint8_t *)s_arr, strlen(s_arr), 0);
    assert(g_arr != 0 && bg_grammar_has_forks(g_arr) == 0);
    uint64_t mp = bg_matcher_new(g_arr);
    int max_depth = 0;
    for (int i = 0; i < 2048; i++) {
        int32_t rc = bg_matcher_accept_token(mp, tok_lb);
        if (rc == BG_ERR_LIMIT) break;
        assert(rc == 1);
        max_depth++;
    }
    assert(max_depth >= 100 && max_depth < 2048);
    bg_matcher_free(mp);

    uint64_t ma = bg_matcher_new(g_arr);
    for (int i = 0; i < max_depth - 2; i++) assert(bg_matcher_accept_token(ma, tok_lb) == 1);
    uint32_t mask9[9];
    for (int i = 0; i < 9; i++) mask9[i] = sent;
    acc = -33;
    assert(bg_matcher_verify_draft(ma, d_lb3, 3, NULL, 0, &acc, 1) == BG_ERR_LIMIT);
    assert(acc == -33);
    assert(bg_matcher_verify_draft(ma, d_lb3, 3, mask9, 9, &acc, 1) == BG_ERR_LIMIT);
    for (int i = 0; i < 9; i++) assert(mask9[i] == sent);
    assert(acc == -33);
    assert(bg_matcher_accept_token(ma, tok_lb) == 1);
    assert(bg_matcher_accept_token(ma, tok_lb) == 1);
    assert(bg_matcher_accept_token(ma, tok_lb) == BG_ERR_LIMIT);
    assert(bg_matcher_rollback(ma, 2) == BG_OK);
    for (int i = 0; i < max_depth - 2; i++) assert(bg_matcher_accept_token(ma, tok_rb) == 1);
    assert(bg_matcher_is_complete(ma) == 1);
    bg_matcher_free(ma);
    bg_grammar_free(g_arr);

    const char *eb_fk = "root ::= \"[\" root \"]\" | \"[\" root \"]\" \"x\" | \"\"";
    uint64_t g_fk = bg_compile_ebnf_ex(vb, (const uint8_t *)eb_fk, strlen(eb_fk),
                                       (const uint8_t *)"root", 4, &err, 1);
    assert(g_fk != 0 && err == BG_OK && bg_grammar_has_forks(g_fk) == 1);
    uint64_t mfp = bg_matcher_new(g_fk);
    int max_fd = 0;
    for (int i = 0; i < 64; i++) {
        int32_t rc = bg_matcher_accept_token(mfp, tok_lb);
        if (rc == BG_ERR_LIMIT) break;
        assert(rc == 1);
        max_fd++;
    }
    assert(max_fd >= 4 && max_fd < 64);
    bg_matcher_free(mfp);

    uint64_t mfl = bg_matcher_new(g_fk);
    for (int i = 0; i < max_fd - 2; i++) assert(bg_matcher_accept_token(mfl, tok_lb) == 1);
    for (int i = 0; i < 9; i++) mask9[i] = sent;
    acc = -44;
    assert(bg_matcher_verify_draft(mfl, d_lb3, 3, NULL, 0, &acc, 1) == BG_ERR_LIMIT);
    assert(acc == -44);
    assert(bg_matcher_verify_draft(mfl, d_lb3, 3, mask9, 9, &acc, 1) == BG_ERR_LIMIT);
    for (int i = 0; i < 9; i++) assert(mask9[i] == sent);
    assert(acc == -44);
    assert(bg_matcher_accept_token(mfl, tok_lb) == 1);
    assert(bg_matcher_accept_token(mfl, tok_lb) == 1);
    assert(bg_matcher_accept_token(mfl, tok_lb) == BG_ERR_LIMIT);
    assert(bg_matcher_rollback(mfl, (uint32_t)max_fd) == BG_OK);
    assert(bg_matcher_rollback(mfl, 1) == BG_ERR_ARGS);
    assert(bg_matcher_is_complete(mfl) == 1);
    bg_matcher_free(mfl);
    bg_grammar_free(g_fk);
    bg_vocab_free(vb);
    assert(blood_cdylib_last_trap() == 0);
}

static void write_digits6(uint8_t *dst, uint32_t n) {
    dst[0] = (uint8_t)('0' + (n / 100000u) % 10u);
    dst[1] = (uint8_t)('0' + (n / 10000u) % 10u);
    dst[2] = (uint8_t)('0' + (n / 1000u) % 10u);
    dst[3] = (uint8_t)('0' + (n / 100u) % 10u);
    dst[4] = (uint8_t)('0' + (n / 10u) % 10u);
    dst[5] = (uint8_t)('0' + (n % 10u));
}

static void test_w2_plain_dfs_yield_r3(void) {
    /* 1. Exact 262,145-token (> MAX_DFS_STACK=262,144) escaped-string counterexample:
       {"type":"string"} with "000000\n".."262144\n" plus invalid "000000\q" and "262144\n"x. */
    const uint32_t n_valid = 262145u;
    const uint32_t n_tok = n_valid + 3u;
    uint32_t *offs = calloc((size_t)n_tok + 1u, sizeof(uint32_t));
    size_t cap = 5u + (size_t)n_valid * 10u + 10u + 11u;
    uint8_t *data = malloc(cap);
    assert(offs && data);

    size_t pos = 0;
    memcpy(data + pos, "<eos>", 5);
    pos += 5;
    offs[1] = (uint32_t)pos;
    for (uint32_t i = 0; i < n_valid; i++) {
        data[pos] = '"';
        write_digits6(data + pos + 1, i);
        data[pos + 7] = '\\';
        data[pos + 8] = 'n';
        data[pos + 9] = '"';
        pos += 10;
        offs[i + 2u] = (uint32_t)pos;
    }
    memcpy(data + pos, "\"000000\\q\"", 10);
    pos += 10;
    offs[n_valid + 2u] = (uint32_t)pos;
    memcpy(data + pos, "\"262144\\n\"x", 11);
    pos += 11;
    offs[n_valid + 3u] = (uint32_t)pos;
    assert(pos == cap);

    uint32_t stop = 0u;
    uint64_t vh = bg_vocab_new_ex(offs, (size_t)n_tok + 1u, data, pos, &stop, 1u, NULL, 0u,
                                  n_tok, BG_FLAG_ZERO_TAIL_PAD, BG_DIALECT_XGRAMMAR);
    assert(vh != 0);
    const char *s_str = "{\"type\":\"string\"}";
    uint64_t gh = bg_compile_json_schema(vh, (const uint8_t *)s_str, strlen(s_str), 0u);
    assert(gh != 0 && bg_grammar_has_forks(gh) == 0);
    uint64_t mh = bg_matcher_new(gh);
    assert(mh != 0);

    uint32_t mw = bg_vocab_mask_words(vh);
    uint32_t *mask = calloc(mw, sizeof(uint32_t));
    assert(mask);
    int32_t rc = bg_matcher_fill_bitmask(mh, mask, mw);
    assert(rc == BG_OK);
    assert((mask[0] & 1u) == 0u);
    for (uint32_t tid = 1u; tid <= n_valid; tid++) {
        assert((mask[tid >> 5] & (1u << (tid & 31u))) != 0u);
    }
    const uint32_t bad_esc = n_valid + 1u;
    const uint32_t bad_trail = n_valid + 2u;
    assert((mask[bad_esc >> 5] & (1u << (bad_esc & 31u))) == 0u);
    assert((mask[bad_trail >> 5] & (1u << (bad_trail & 31u))) == 0u);
    assert(bg_matcher_probe_token(mh, 0) == 0);
    assert(bg_matcher_probe_token(mh, 1) == 1);
    assert(bg_matcher_probe_token(mh, 1025) == 1);
    assert(bg_matcher_probe_token(mh, (int32_t)n_valid) == 1);
    assert(bg_matcher_probe_token(mh, (int32_t)bad_esc) == 0);
    assert(bg_matcher_probe_token(mh, (int32_t)bad_trail) == 0);
    bg_matcher_free(mh);
    bg_grammar_free(gh);
    bg_vocab_free(vh);

    /* 2. Same 262,145-token scale for unquoted plain DFA (structural tag sequence of
       regex `[0-9]+` + const_string `"xy"`, emitting `Inst.Dfa` rather than `Inst.PatSeg`). */
    pos = 0;
    memcpy(data + pos, "<eos>", 5);
    pos += 5;
    offs[1] = (uint32_t)pos;
    for (uint32_t i = 0; i < n_valid; i++) {
        write_digits6(data + pos, i);
        data[pos + 6] = 'x';
        data[pos + 7] = 'y';
        pos += 8;
        offs[i + 2u] = (uint32_t)pos;
    }
    memcpy(data + pos, "000000xz", 8);
    pos += 8;
    offs[n_valid + 2u] = (uint32_t)pos;
    memcpy(data + pos, "262144x", 7);
    pos += 7;
    offs[n_valid + 3u] = (uint32_t)pos;

    uint64_t v_du = bg_vocab_new_ex(offs, (size_t)n_tok + 1u, data, pos, &stop, 1u, NULL, 0u,
                                    n_tok, BG_FLAG_ZERO_TAIL_PAD, BG_DIALECT_XGRAMMAR);
    assert(v_du != 0);
    const char *tag_du =
        "{\"type\":\"structural_tag\",\"format\":{\"type\":\"sequence\","
        "\"elements\":[{\"type\":\"regex\",\"regex\":\"[0-9]+\"},"
        "{\"type\":\"const_string\",\"value\":\"xy\"}]}}";
    uint64_t g_du = bg_compile_structural_tag(v_du, (const uint8_t *)tag_du, strlen(tag_du), 0u);
    assert(g_du != 0 && bg_vocab_last_error(v_du) == BG_OK && bg_grammar_has_forks(g_du) == 0);
    uint64_t m_du = bg_matcher_new(g_du);
    assert(m_du != 0);
    memset(mask, 0, mw * sizeof(uint32_t));
    assert(bg_matcher_fill_bitmask(m_du, mask, mw) == BG_OK);
    assert((mask[0] & 1u) == 0u);
    for (uint32_t tid = 1u; tid <= n_valid; tid++) {
        assert((mask[tid >> 5] & (1u << (tid & 31u))) != 0u);
    }
    assert((mask[(n_valid + 1u) >> 5] & (1u << ((n_valid + 1u) & 31u))) == 0u);
    assert((mask[(n_valid + 2u) >> 5] & (1u << ((n_valid + 2u) & 31u))) != 0u);
    assert(bg_matcher_probe_token(m_du, 0) == 0);
    assert(bg_matcher_probe_token(m_du, 1) == 1);
    assert(bg_matcher_probe_token(m_du, 1025) == 1);
    assert(bg_matcher_probe_token(m_du, (int32_t)n_valid) == 1);
    assert(bg_matcher_probe_token(m_du, (int32_t)(n_valid + 1u)) == 0);
    assert(bg_matcher_probe_token(m_du, (int32_t)(n_valid + 2u)) == 1);
    bg_matcher_free(m_du);
    bg_grammar_free(g_du);
    bg_vocab_free(v_du);

    /* 3. Same 262,145-token scale for quoted plain DFA (array of `^(?:[0-9]{6})$` strings,
       non-capturing group emits `Inst.Dfa` rather than `Inst.PatStr`). */
    pos = 0;
    memcpy(data + pos, "<eos>", 5);
    pos += 5;
    offs[1] = (uint32_t)pos;
    for (uint32_t i = 0; i < n_valid; i++) {
        data[pos] = '"';
        write_digits6(data + pos + 1, i);
        data[pos + 7] = '"';
        data[pos + 8] = ']';
        pos += 9;
        offs[i + 2u] = (uint32_t)pos;
    }
    memcpy(data + pos, "\"000000\"z", 9);
    pos += 9;
    offs[n_valid + 2u] = (uint32_t)pos;
    data[pos++] = '[';
    offs[n_valid + 3u] = (uint32_t)pos;

    uint64_t v_dq = bg_vocab_new_ex(offs, (size_t)n_tok + 1u, data, pos, &stop, 1u, NULL, 0u,
                                    n_tok, BG_FLAG_ZERO_TAIL_PAD, BG_DIALECT_XGRAMMAR);
    assert(v_dq != 0);
    const char *s_dq = "{\"type\":\"array\",\"items\":{\"type\":\"string\",\"pattern\":\"^(?:[0-9]{6})$\"}}";
    uint64_t g_dq = bg_compile_json_schema(v_dq, (const uint8_t *)s_dq, strlen(s_dq), 0u);
    assert(g_dq != 0 && bg_grammar_has_forks(g_dq) == 0);
    uint64_t m_dq = bg_matcher_new(g_dq);
    assert(m_dq != 0);
    assert(bg_matcher_accept_token(m_dq, (int32_t)(n_valid + 2u)) == 1);
    memset(mask, 0, mw * sizeof(uint32_t));
    assert(bg_matcher_fill_bitmask(m_dq, mask, mw) == BG_OK);
    assert((mask[0] & 1u) == 0u);
    for (uint32_t tid = 1u; tid <= n_valid; tid++) {
        assert((mask[tid >> 5] & (1u << (tid & 31u))) != 0u);
    }
    assert((mask[(n_valid + 1u) >> 5] & (1u << ((n_valid + 1u) & 31u))) == 0u);
    assert(bg_matcher_probe_token(m_dq, 0) == 0);
    assert(bg_matcher_probe_token(m_dq, 1) == 1);
    assert(bg_matcher_probe_token(m_dq, 1025) == 1);
    assert(bg_matcher_probe_token(m_dq, (int32_t)n_valid) == 1);
    assert(bg_matcher_probe_token(m_dq, (int32_t)(n_valid + 1u)) == 0);
    bg_matcher_free(m_dq);
    bg_grammar_free(g_dq);
    bg_vocab_free(v_dq);

    free(mask);
    free(data);
    free(offs);

    /* 4. Exact 262,145-token mixed-edge BG_FLAG_ANY_WHITESPACE counterexample:
       262,142 distinct 18-byte space/tab prefixes + "" followed by 3 tokens sharing a
       19-space prefix in exact insertion order: "a", "\na", "\nb" (literal backslash + n).
       Generic DFS LIFO order succeeds at MAX_DFS_STACK=262,144; plain-DFS yield must retry. */
    const uint32_t ws_pre = 262142u;
    const uint32_t ws_ntok = ws_pre + 3u;
    const size_t ws_cap = (size_t)(ws_pre + 1u) * 20u + 22u + 24u + 24u;
    uint32_t *ws_offs = calloc((size_t)ws_ntok + 2u, sizeof(uint32_t));
    uint8_t *ws_data = malloc(ws_cap);
    assert(ws_offs && ws_data);

    size_t wp = 0;
    for (uint32_t i = 0; i < ws_pre; i++) {
        for (uint32_t b = 0; b < 18u; b++) {
            ws_data[wp++] = ((i >> b) & 1u) ? (uint8_t)'\t' : (uint8_t)' ';
        }
        ws_data[wp++] = '"';
        ws_data[wp++] = '"';
        ws_offs[i + 1u] = (uint32_t)wp;
    }
    memset(ws_data + wp, ' ', 19u); wp += 19u;
    memcpy(ws_data + wp, "\"a\"", 3u); wp += 3u;
    ws_offs[ws_pre + 1u] = (uint32_t)wp;
    memset(ws_data + wp, ' ', 19u); wp += 19u;
    memcpy(ws_data + wp, "\"\\na\"", 5u); wp += 5u;
    ws_offs[ws_pre + 2u] = (uint32_t)wp;
    memset(ws_data + wp, ' ', 19u); wp += 19u;
    memcpy(ws_data + wp, "\"\\nb\"", 5u); wp += 5u;
    ws_offs[ws_pre + 3u] = (uint32_t)wp;

    uint64_t v_ws = bg_vocab_new_ex(ws_offs, (size_t)ws_ntok + 1u, ws_data, wp, NULL, 0u, NULL, 0u,
                                    ws_ntok, BG_FLAG_ZERO_TAIL_PAD, BG_DIALECT_XGRAMMAR);
    assert(v_ws != 0);
    const char *s_ws = "{\"type\":\"array\",\"items\":{\"type\":\"string\"}}";
    uint64_t g_ws = bg_compile_json_schema(v_ws, (const uint8_t *)s_ws, strlen(s_ws),
                                           BG_FLAG_ANY_WHITESPACE);
    assert(g_ws != 0 && bg_vocab_last_error(v_ws) == BG_OK && bg_grammar_has_forks(g_ws) == 0);
    uint64_t m_ws = bg_matcher_new(g_ws);
    assert(m_ws != 0);
    const uint8_t lb = '[';
    assert(bg_matcher_accept_bytes(m_ws, &lb, 1u) == 1);
    uint32_t ws_mw = bg_vocab_mask_words(v_ws);
    uint32_t *ws_mask = calloc(ws_mw, sizeof(uint32_t));
    assert(ws_mask != NULL);
    assert(bg_matcher_fill_bitmask(m_ws, ws_mask, ws_mw) == BG_OK);
    for (uint32_t tid = 0; tid < ws_ntok; tid++) {
        assert((ws_mask[tid >> 5] & (1u << (tid & 31u))) != 0u);
    }
    assert((ws_mask[ws_mw - 1u] & ~1u) == 0u);
    bg_matcher_free(m_ws);
    bg_grammar_free(g_ws);
    bg_vocab_free(v_ws);

    /* 5. One extra 18-byte prefix (262,143 + 3 = 262,146 tokens) exceeds MAX_DFS_STACK under
       both plain and generic DFS: must return BG_ERR_LIMIT and leave 0xdead_bee0 untouched. */
    const uint32_t ov_pre = ws_pre + 1u;
    const uint32_t ov_ntok = ov_pre + 3u;
    wp = (size_t)ws_pre * 20u;
    for (uint32_t b = 0; b < 18u; b++) {
        ws_data[wp++] = ((ws_pre >> b) & 1u) ? (uint8_t)'\t' : (uint8_t)' ';
    }
    ws_data[wp++] = '"';
    ws_data[wp++] = '"';
    ws_offs[ov_pre] = (uint32_t)wp;
    memset(ws_data + wp, ' ', 19u); wp += 19u;
    memcpy(ws_data + wp, "\"a\"", 3u); wp += 3u;
    ws_offs[ov_pre + 1u] = (uint32_t)wp;
    memset(ws_data + wp, ' ', 19u); wp += 19u;
    memcpy(ws_data + wp, "\"\\na\"", 5u); wp += 5u;
    ws_offs[ov_pre + 2u] = (uint32_t)wp;
    memset(ws_data + wp, ' ', 19u); wp += 19u;
    memcpy(ws_data + wp, "\"\\nb\"", 5u); wp += 5u;
    ws_offs[ov_pre + 3u] = (uint32_t)wp;
    assert(wp == ws_cap);

    uint64_t v_ov = bg_vocab_new_ex(ws_offs, (size_t)ov_ntok + 1u, ws_data, wp, NULL, 0u, NULL, 0u,
                                    ov_ntok, BG_FLAG_ZERO_TAIL_PAD, BG_DIALECT_XGRAMMAR);
    assert(v_ov != 0);
    uint64_t g_ov = bg_compile_json_schema(v_ov, (const uint8_t *)s_ws, strlen(s_ws),
                                           BG_FLAG_ANY_WHITESPACE);
    assert(g_ov != 0 && bg_vocab_last_error(v_ov) == BG_OK && bg_grammar_has_forks(g_ov) == 0);
    uint64_t m_ov = bg_matcher_new(g_ov);
    assert(m_ov != 0);
    assert(bg_matcher_accept_bytes(m_ov, &lb, 1u) == 1);
    const uint32_t sentinel = 0xdeadbee0u;
    for (uint32_t w = 0; w < ws_mw; w++) {
        ws_mask[w] = sentinel;
    }
    assert(bg_matcher_fill_bitmask(m_ov, ws_mask, ws_mw) == BG_ERR_LIMIT);
    for (uint32_t w = 0; w < ws_mw; w++) {
        assert(ws_mask[w] == sentinel);
    }
    bg_matcher_free(m_ov);
    bg_grammar_free(g_ov);
    bg_vocab_free(v_ov);

    free(ws_mask);
    free(ws_data);
    free(ws_offs);
    assert(blood_cdylib_last_trap() == 0);
}


typedef struct {
    uint64_t gh;
    uint32_t mw;
    uint32_t ref_mask[4];
} W3MtArg;

static void *w3_shared_vocab_worker(void *argp) {
    W3MtArg *a = (W3MtArg *)argp;
    (void)blood_thread_enter();
    uint32_t mask[4];
    for (int i = 0; i < 64; i++) {
        uint64_t mh = bg_matcher_new(a->gh);
        assert(mh != 0);
        memset(mask, 0, sizeof(mask));
        assert(bg_matcher_fill_bitmask(mh, mask, a->mw) == BG_OK);
        for (uint32_t w = 0; w < a->mw; w++) {
            assert(mask[w] == a->ref_mask[w]);
        }
        bg_matcher_free(mh);
    }
    blood_thread_leave();
    return NULL;
}

static void test_w3_radix_and_shared_vocab(void) {
    /* 1. Adversarial vocab: N=0 rejected cleanly only on invalid offsets; N=0 with [0] succeeds */
    const uint32_t z_off[1] = {0u};
    uint64_t v0 = bg_vocab_new_ex(z_off, 1u, NULL, 0u, NULL, 0u, NULL, 0u, 0u, 0u, BG_DIALECT_XGRAMMAR);
    assert(v0 != 0);
    assert(bg_vocab_size(v0) == 0u);
    bg_vocab_free(v0);

    /* 2. Duplicates (>32) + longer prefix + NUL + control + invalid UTF-8 + 4KB token + < after quote */
    const uint32_t n_tok = 46u;
    uint32_t offs[47];
    uint8_t *data = (uint8_t *)malloc(8192u);
    assert(data != NULL);
    uint32_t pos = 0u;
    offs[0] = 0u;
    uint32_t idx = 1u;
    for (uint32_t i = 0; i < 35u; i++) { data[pos++] = 'a'; offs[idx++] = pos; }
    data[pos++] = 'a'; data[pos++] = 'b'; offs[idx++] = pos;
    data[pos++] = '"'; offs[idx++] = pos;
    data[pos++] = 0x00u; data[pos++] = 'x'; offs[idx++] = pos;
    data[pos++] = 0x01u; offs[idx++] = pos;
    data[pos++] = '\\'; data[pos++] = 'n'; offs[idx++] = pos;
    data[pos++] = '"'; data[pos++] = '<'; offs[idx++] = pos;
    data[pos++] = 0xffu; offs[idx++] = pos;
    data[pos++] = 0xc3u; data[pos++] = 0xa9u; offs[idx++] = pos;
    data[pos++] = 0xc3u; offs[idx++] = pos;
    for (uint32_t i = 0; i < 4096u; i++) { data[pos++] = 'k'; }
    offs[idx++] = pos;
    data[pos++] = '<'; data[pos++] = 'e'; data[pos++] = '>'; offs[idx++] = pos; /* stop token 45 */
    assert(idx == n_tok + 1u);
    const uint32_t stop_id = 45u;
    const char *schema = "{\"type\":\"string\"}";
    const uint32_t dialects[3] = { BG_DIALECT_XGRAMMAR, BG_DIALECT_LLGUIDANCE, BG_DIALECT_RFC8259 };
    for (int di = 0; di < 3; di++) {
        uint64_t vh = bg_vocab_new_ex(offs, n_tok + 1u, data, pos, &stop_id, 1u, NULL, 0u, n_tok, 0u, dialects[di]);
        assert(vh != 0);
        int32_t err = 0;
        uint64_t gh = bg_compile_json_schema_ex(vh, (const uint8_t *)schema, strlen(schema), 0u, -1, &err, 1u);
        assert(gh != 0);
        uint64_t mh = bg_matcher_new(gh);
        assert(mh != 0);
        assert(bg_matcher_accept_token(mh, 36) == 1); /* opening '"' */
        uint32_t mw = bg_vocab_mask_words(vh);
        assert(mw == 2u);
        uint32_t mask[2] = {0u, 0u};
        assert(bg_matcher_fill_bitmask(mh, mask, mw) == BG_OK);
        for (uint32_t t = 0; t < n_tok; t++) {
            int32_t pr = bg_matcher_probe_token(mh, (int32_t)t);
            assert(pr == 0 || pr == 1);
            int32_t bit = (int32_t)((mask[t >> 5u] >> (t & 31u)) & 1u);
            assert(pr == bit);
        }
        /* All 35 duplicate "a" tokens + "ab" + 4KB "k" token allowed; 0xff & stop rejected */
        for (uint32_t t = 0; t <= 35u; t++) { assert(((mask[t >> 5u] >> (t & 31u)) & 1u) == 1u); }
        assert(((mask[44u >> 5u] >> (44u & 31u)) & 1u) == 1u);
        assert(((mask[41u >> 5u] >> (41u & 31u)) & 1u) == 0u);
        assert(((mask[45u >> 5u] >> (45u & 31u)) & 1u) == 0u);
        bg_matcher_free(mh);
        bg_grammar_free(gh);
        bg_vocab_free(vh);
    }
    free(data);

    /* 3. 8-thread concurrent Shared<VocabIndex> reads with bg_vocab_free called while grammar lives */
    const char *toks[6] = { "{", "\"a\"", ":", "1", "}", "<eos>" };
    uint32_t toffs[7];
    uint8_t tdata[32];
    uint32_t tp = 0u;
    toffs[0] = 0u;
    for (int i = 0; i < 6; i++) {
        size_t l = strlen(toks[i]);
        memcpy(tdata + tp, toks[i], l);
        tp += (uint32_t)l;
        toffs[i + 1] = tp;
    }
    const uint32_t s5 = 5u;
    uint64_t vh = bg_vocab_new_ex(toffs, 7u, tdata, tp, &s5, 1u, NULL, 0u, 6u, 0u, BG_DIALECT_XGRAMMAR);
    assert(vh != 0);
    const char *obj_s = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}";
    int32_t err = 0;
    uint64_t gh = bg_compile_json_schema_ex(vh, (const uint8_t *)obj_s, strlen(obj_s), 0u, -1, &err, 1u);
    assert(gh != 0);
    uint32_t mw = bg_vocab_mask_words(vh);
    assert(mw <= 4u);
    /* Drop caller's vocab handle before workers start; Shared<VocabIndex> must remain live via gh */
    bg_vocab_free(vh);
    W3MtArg arg;
    memset(&arg, 0, sizeof(arg));
    arg.gh = gh;
    arg.mw = mw;
    uint64_t rm = bg_matcher_new(gh);
    assert(rm != 0);
    assert(bg_matcher_fill_bitmask(rm, arg.ref_mask, mw) == BG_OK);
    bg_matcher_free(rm);
    pthread_t th[8];
    for (int i = 0; i < 8; i++) {
        assert(pthread_create(&th[i], NULL, w3_shared_vocab_worker, &arg) == 0);
    }
    for (int i = 0; i < 8; i++) {
        pthread_join(th[i], NULL);
    }
    bg_grammar_free(gh);
    assert(blood_cdylib_last_trap() == 0);
}

typedef struct {
    uint64_t gh;
    uint32_t mw;
    uint32_t ref_mask[4];
} W4MtArg;

static void *w4_cache_evict_worker(void *p) {
    W4MtArg *a = (W4MtArg *)p;
    (void)blood_thread_enter();
    uint32_t mask[4];
    for (int i = 0; i < 64; i++) {
        uint64_t mh = bg_matcher_new(a->gh);
        assert(mh != 0);
        assert(bg_matcher_fill_bitmask(mh, mask, a->mw) == BG_OK);
        assert(memcmp(mask, a->ref_mask, a->mw * 4u) == 0);
        if ((i & 3) == 0) {
            uint64_t cm = bg_matcher_clone_reset(mh);
            assert(cm != 0);
            assert(bg_matcher_fill_bitmask(cm, mask, a->mw) == BG_OK);
            assert(memcmp(mask, a->ref_mask, a->mw * 4u) == 0);
            bg_matcher_free(cm);
        }
        bg_matcher_free(mh);
    }
    blood_thread_leave();
    return NULL;
}

static void test_w4_regressions(void) {
    const uint32_t offs[6] = {0u, 1u, 2u, 3u, 4u, 5u};
    const uint8_t data[5] = {'{', '}', '"', 'a', '1'};
    const uint32_t stop_id = 4u;
    uint64_t vh1 = bg_vocab_new(offs, 6u, data, 5u, &stop_id, 1u, BG_DIALECT_XGRAMMAR);
    assert(vh1 != 0);
    const char *sch = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}";
    uint64_t gh1 = bg_compile_json_schema(vh1, (const uint8_t *)sch, strlen(sch), BG_FLAG_ANY_WHITESPACE);
    assert(gh1 != 0);
    uint64_t m1 = bg_matcher_new(gh1);
    assert(m1 != 0);

    uint32_t ref[1] = {0u}, got[1] = {0u};
    assert(bg_matcher_fill_bitmask(m1, ref, 1u) == BG_OK);

    /* Concurrent shared cache probe + clone_reset */
    W4MtArg arg;
    memset(&arg, 0, sizeof(arg));
    arg.gh = gh1;
    arg.mw = 1u;
    arg.ref_mask[0] = ref[0];
    pthread_t th[8];
    for (int i = 0; i < 8; i++) assert(pthread_create(&th[i], NULL, w4_cache_evict_worker, &arg) == 0);
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);

    /* Free BOTH vocab and grammar while matcher survives; clone_reset and fill must keep working */
    bg_vocab_free(vh1);
    bg_grammar_free(gh1);
    assert(bg_matcher_fill_bitmask(m1, got, 1u) == BG_OK);
    assert(got[0] == ref[0]);
    uint64_t m1_clone = bg_matcher_clone_reset(m1);
    assert(m1_clone != 0);
    assert(bg_matcher_fill_bitmask(m1_clone, got, 1u) == BG_OK);
    assert(got[0] == ref[0]);

    /* Recreate a second vocab and confirm batch rejects vocab mismatch across distinct vocab_ids */
    uint64_t vh2 = bg_vocab_new(offs, 6u, data, 5u, &stop_id, 1u, BG_DIALECT_XGRAMMAR);
    assert(vh2 != 0);
    uint64_t gh2 = bg_compile_json_schema(vh2, (const uint8_t *)sch, strlen(sch), BG_FLAG_ANY_WHITESPACE);
    assert(gh2 != 0);
    uint64_t m2 = bg_matcher_new(gh2);
    assert(m2 != 0);
    uint64_t pair[2] = {m1, m2};
    uint32_t out2[2] = {0u, 0u};
    assert(bg_batch_fill_bitmask(pair, 2u, out2, 2u, 1u) == BG_ERR_VOCAB_MISMATCH);

    /* Tokenless batch: duplicate handle rejected; unsorted & indexed handles fill matching rows */
    uint64_t dup[2] = {m1, m1};
    assert(bg_batch_fill_bitmask(dup, 2u, out2, 2u, 1u) == BG_ERR_ARGS);
    uint64_t rev[2] = {m1 > m1_clone ? m1 : m1_clone, m1 > m1_clone ? m1_clone : m1};
    assert(bg_batch_fill_bitmask(rev, 2u, out2, 2u, 1u) == BG_OK);
    assert(out2[0] == ref[0] && out2[1] == ref[0]);
    int32_t ridx[2] = {2, 0};
    uint32_t out3[3] = {0u, 0xdeadbeefu, 0u};
    uint8_t acc2[2] = {0u, 0u};
    assert(bg_accept_and_fill_batch_indexed(rev, 2u, NULL, 0u, ridx, 2u, out3, 3u, 1u, acc2, 2u) == BG_OK);
    assert(out3[0] == ref[0] && out3[1] == 0xdeadbeefu && out3[2] == ref[0] && acc2[0] == 1u && acc2[1] == 1u);

    bg_matcher_free(m2);
    bg_grammar_free(gh2);
    bg_vocab_free(vh2);
    bg_matcher_free(m1_clone);
    bg_matcher_free(m1);
    assert(blood_cdylib_last_trap() == 0);
}
int main(void) {
    (void)blood_thread_enter();
    assert(bg_abi_version() == BG_ABI_VERSION);
    test_lifetime_and_preflight();
    test_grammar_contracts();
    test_override_and_unicode();
    test_r2_capi_regressions();
    test_r3_capi_regressions();
    test_r4_capi_regressions();
    test_w2_verify_draft();
    test_w2_verify_draft_r2();
    test_w2_plain_dfs_yield_r3();
    test_w3_radix_and_shared_vocab();
    test_w4_regressions();
    blood_thread_leave();
    puts("test_capi: OK");
    return 0;
}
