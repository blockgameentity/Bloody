/* A tiny C library: one plain function, and one that calls back for every number. */
#include <stddef.h>

double stats_mean(const double *xs, size_t n) {
    double total = 0;
    for (size_t i = 0; i < n; i++) total += xs[i];
    return n > 0 ? total / (double)n : 0;
}

void stats_each(const double *xs, size_t n, void (*visit)(double x, void *ctx), void *ctx) {
    for (size_t i = 0; i < n; i++) visit(xs[i], ctx);
}
