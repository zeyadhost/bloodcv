#include <stdio.h>
#include <stdlib.h>

extern void bcv_alloc_stats_reset(void);
extern void bcv_alloc_stats_write(void);

int main(void) {
    /* Warm libc TLS caches before reset so the 100 measured mallocs/frees are exact. */
    void* warm[32];
    for (int i = 0; i < 32; ++i) warm[i] = malloc(64);
    for (int i = 0; i < 32; ++i) free(warm[i]);

    bcv_alloc_stats_reset();
    void* p[100];
    for (int i = 0; i < 100; ++i) {
        p[i] = malloc(64);
        ((volatile char*)p[i])[0] = (char)i;
    }
    for (int i = 0; i < 100; ++i) free(p[i]);
    bcv_alloc_stats_write();
    return 0;
}
