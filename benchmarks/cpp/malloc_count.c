/* LD_PRELOAD malloc/calloc/realloc/free/posix_memalign/aligned_alloc interposer.
 *
 * Uses glibc's internal __libc_* entry points (no dlsym recursion risk) and a 16-byte
 * header { uint64_t size; uint64_t base; } immediately before each returned pointer.
 * All pointers returned by malloc/calloc/realloc/posix_memalign are at least 16-byte aligned.
 * Thread-safe via C11 atomics (relaxed ordering; peak tracked with CAS loop).
 *
 * Build:
 *   gcc -O2 -std=c11 -shared -fPIC malloc_count.c -o build/libmalloc_count.so
 *
 * Usage:
 *   LD_PRELOAD=./libmalloc_count.so BCV_ALLOC_OUT=out.json ./target
 * Or call exported bcv_alloc_stats_reset() before a measured region and
 * bcv_alloc_stats_write() after it to snapshot only that region (destructor is a no-op
 * once bcv_alloc_stats_write() has written the file).
 */
#define _GNU_SOURCE 1
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* glibc internal allocator entry points: never re-enter our interposed symbols. */
extern void* __libc_malloc(size_t size);
extern void* __libc_calloc(size_t nmemb, size_t size);
extern void* __libc_realloc(void* ptr, size_t size);
extern void __libc_free(void* ptr);

typedef struct {
    uint64_t size;
    uint64_t base;
} hdr_t;

_Static_assert(sizeof(hdr_t) == 16, "header must be 16 bytes");

static _Atomic uint64_t g_alloc_calls = 0;
static _Atomic uint64_t g_realloc_calls = 0;
static _Atomic uint64_t g_free_calls = 0;
static _Atomic uint64_t g_bytes_allocated_total = 0;
static _Atomic int64_t g_live_bytes = 0;
static _Atomic int64_t g_peak_live_bytes = 0;
static _Atomic int g_written = 0;

static void track_alloc(size_t size) {
    atomic_fetch_add_explicit(&g_alloc_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_bytes_allocated_total, (uint64_t)size, memory_order_relaxed);
    int64_t live = atomic_fetch_add_explicit(&g_live_bytes, (int64_t)size, memory_order_relaxed) + (int64_t)size;
    int64_t peak = atomic_load_explicit(&g_peak_live_bytes, memory_order_relaxed);
    while (live > peak &&
           !atomic_compare_exchange_weak_explicit(&g_peak_live_bytes, &peak, live, memory_order_relaxed, memory_order_relaxed)) {
    }
}

static void* raw_malloc(size_t size) {
    hdr_t* h = (hdr_t*)__libc_malloc(size + sizeof(hdr_t));
    if (!h) return NULL;
    h->size = (uint64_t)size;
    h->base = (uint64_t)(uintptr_t)h;
    return (void*)(h + 1);
}

static void raw_free(void* ptr) {
    hdr_t* h = ((hdr_t*)ptr) - 1;
    __libc_free((void*)(uintptr_t)h->base);
}

void* malloc(size_t size) {
    void* p = raw_malloc(size);
    if (p) track_alloc(size);
    return p;
}

void* calloc(size_t nmemb, size_t size) {
    if (size != 0 && nmemb > (size_t)-1 / size) {
        errno = ENOMEM;
        return NULL;
    }
    size_t total = nmemb * size;
    hdr_t* h = (hdr_t*)__libc_malloc(total + sizeof(hdr_t));
    if (!h) return NULL;
    h->size = (uint64_t)total;
    h->base = (uint64_t)(uintptr_t)h;
    if (total) memset(h + 1, 0, total);
    track_alloc(total);
    return (void*)(h + 1);
}

void free(void* ptr) {
    if (!ptr) return;
    hdr_t* h = ((hdr_t*)ptr) - 1;
    atomic_fetch_add_explicit(&g_free_calls, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_live_bytes, -(int64_t)h->size, memory_order_relaxed);
    raw_free(ptr);
}

void* realloc(void* ptr, size_t size) {
    atomic_fetch_add_explicit(&g_realloc_calls, 1, memory_order_relaxed);
    if (!ptr) {
        void* p = raw_malloc(size);
        if (p) {
            atomic_fetch_add_explicit(&g_bytes_allocated_total, (uint64_t)size, memory_order_relaxed);
            atomic_fetch_add_explicit(&g_live_bytes, (int64_t)size, memory_order_relaxed);
        }
        return p;
    }
    hdr_t* oldh = ((hdr_t*)ptr) - 1;
    size_t old_size = (size_t)oldh->size;
    if (size == 0) {
        atomic_fetch_add_explicit(&g_live_bytes, -(int64_t)old_size, memory_order_relaxed);
        raw_free(ptr);
        return NULL;
    }
    void* np = raw_malloc(size);
    if (!np) return NULL;
    memcpy(np, ptr, old_size < size ? old_size : size);
    raw_free(ptr);
    atomic_fetch_add_explicit(&g_bytes_allocated_total, (uint64_t)size, memory_order_relaxed);
    int64_t live = atomic_fetch_add_explicit(&g_live_bytes, (int64_t)size - (int64_t)old_size, memory_order_relaxed)
                   + ((int64_t)size - (int64_t)old_size);
    int64_t peak = atomic_load_explicit(&g_peak_live_bytes, memory_order_relaxed);
    while (live > peak &&
           !atomic_compare_exchange_weak_explicit(&g_peak_live_bytes, &peak, live, memory_order_relaxed, memory_order_relaxed)) {
    }
    return np;
}

int posix_memalign(void** memptr, size_t alignment, size_t size) {
    if (alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0) return EINVAL;
    if (alignment <= 16) {
        void* p = malloc(size);
        if (!p) return ENOMEM;
        *memptr = p;
        return 0;
    }
    hdr_t* h = (hdr_t*)__libc_malloc(size + sizeof(hdr_t) + alignment);
    if (!h) return ENOMEM;
    uintptr_t raw = (uintptr_t)h;
    uintptr_t aligned = (raw + sizeof(hdr_t) + alignment - 1) & ~(uintptr_t)(alignment - 1);
    hdr_t* out_h = ((hdr_t*)aligned) - 1;
    out_h->size = (uint64_t)size;
    out_h->base = (uint64_t)raw;
    track_alloc(size);
    *memptr = (void*)aligned;
    return 0;
}

void* aligned_alloc(size_t alignment, size_t size) {
    void* p = NULL;
    if (posix_memalign(&p, alignment, size) != 0) return NULL;
    return p;
}

void bcv_alloc_stats_reset(void) {
    atomic_store_explicit(&g_alloc_calls, 0, memory_order_relaxed);
    atomic_store_explicit(&g_realloc_calls, 0, memory_order_relaxed);
    atomic_store_explicit(&g_free_calls, 0, memory_order_relaxed);
    atomic_store_explicit(&g_bytes_allocated_total, 0, memory_order_relaxed);
    atomic_store_explicit(&g_live_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_peak_live_bytes, 0, memory_order_relaxed);
    atomic_store_explicit(&g_written, 0, memory_order_relaxed);
}

void bcv_alloc_stats_write(void) {
    int expected = 0;
    if (!atomic_compare_exchange_strong(&g_written, &expected, 1)) return;
    const char* path = getenv("BCV_ALLOC_OUT");
    if (!path || !*path) return;

    uint64_t a = atomic_load_explicit(&g_alloc_calls, memory_order_relaxed);
    uint64_t rc = atomic_load_explicit(&g_realloc_calls, memory_order_relaxed);
    uint64_t fc = atomic_load_explicit(&g_free_calls, memory_order_relaxed);
    uint64_t tot = atomic_load_explicit(&g_bytes_allocated_total, memory_order_relaxed);
    int64_t live = atomic_load_explicit(&g_live_bytes, memory_order_relaxed);
    int64_t peak = atomic_load_explicit(&g_peak_live_bytes, memory_order_relaxed);
    if (live < 0) live = 0;

    char buf[512];
    int n = snprintf(buf, sizeof(buf),
                     "{\n"
                     "  \"alloc_calls\": %llu,\n"
                     "  \"realloc_calls\": %llu,\n"
                     "  \"free_calls\": %llu,\n"
                     "  \"bytes_allocated_total\": %llu,\n"
                     "  \"live_bytes\": %lld,\n"
                     "  \"peak_live_bytes\": %lld\n"
                     "}\n",
                     (unsigned long long)a, (unsigned long long)rc, (unsigned long long)fc,
                     (unsigned long long)tot, (long long)live, (long long)peak);
    if (n <= 0) return;
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    ssize_t written = write(fd, buf, (size_t)n);
    (void)written;
    close(fd);
}

__attribute__((destructor)) static void bcv_alloc_dtor(void) {
    bcv_alloc_stats_write();
}
