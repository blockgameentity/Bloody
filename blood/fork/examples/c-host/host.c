/* A C program that calls the Blood library in words.blood. */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "words.h"

/* A Blood slice is a pointer and a length. */
#define TEXT(s) (const uint8_t *)(s), strlen(s)

static void fail(const char *why) {
    fprintf(stderr, "%s\n", why);
    exit(1);
}

/* A trap normally ends the call, not the program, so ask after each call. */
static void check_trap(void) {
    if (blood_last_trap_code() != 0) fail(blood_last_trap_msg());
}

/* Blood calls this for each word. `context` is what `main` passed to `words_each`. */
static void add_length(void *context, const uint8_t *word, size_t len) {
    (void)word;
    *(size_t *)context += len;
}

/* Each thread has its own trap record, so it checks for itself. NULL means all went well. */
static void *count_three(void *result) {
    *(uint64_t *)result = words_count(TEXT("one two three"));
    if (blood_last_trap_code() == 0) return NULL;
    fprintf(stderr, "%s\n", blood_last_trap_msg());
    return result;
}

int main(void) {
    const char *text = "  the quick   brown fox ";

    /* The buffer is ours: ask for its size, then have it filled. */
    size_t size = words_tidy(TEXT(text), NULL, 0);
    check_trap();
    char *tidy = calloc(size + 1, 1);
    if (!tidy) fail("out of memory");
    words_tidy(TEXT(text), (uint8_t *)tidy, size);
    check_trap();
    printf("tidy: %s\n", tidy);
    free(tidy);

    /* A callback with its own context. */
    size_t letters = 0;
    words_each(TEXT(text), (blood_cfn_t)add_length, &letters);
    check_trap();
    printf("letters: %zu\n", letters);

    /* An empty text has no words, so this call divides by zero. It traps and returns 0. */
    uint64_t average = words_average(TEXT(""));
    if (blood_last_trap_code() != 0) printf("average: %llu, %s\n", (unsigned long long)average, blood_last_trap_msg());

    /* Any thread can call the library. Only `main` ends the program, once the threads are done. */
    pthread_t threads[4];
    uint64_t counts[4], sum = 0;
    int started = 0, good = 0;
    while (started < 4 && pthread_create(&threads[started], NULL, count_three, &counts[started]) == 0) started++;
    for (int i = 0; i < started; i++) {
        void *failed;
        if (pthread_join(threads[i], &failed) != 0 || failed) continue;
        sum += counts[i];
        good++;
    }
    if (good < 4) fail("a thread failed");
    printf("words counted on 4 threads: %llu\n", (unsigned long long)sum);
    return 0;
}
