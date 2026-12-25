/* Times libFLAC decoding from memory: flac_bench in.flac reps. Same arguments and output as
 * src/bin/flacbench.rs: best time and a hash of the interleaved samples (MD5 check off). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <FLAC/stream_decoder.h>

typedef struct {
    const uint8_t *data;
    size_t size, pos;
    int32_t *pcm;
    size_t len, cap;
    unsigned bits, rate, channels;
    int failed;
} Ctx;

static FLAC__StreamDecoderReadStatus on_read(const FLAC__StreamDecoder *d, FLAC__byte *buf, size_t *n, void *p) {
    Ctx *c = p;
    (void)d;
    if (*n > c->size - c->pos) *n = c->size - c->pos;
    memcpy(buf, c->data + c->pos, *n);
    c->pos += *n;
    return *n ? FLAC__STREAM_DECODER_READ_STATUS_CONTINUE : FLAC__STREAM_DECODER_READ_STATUS_END_OF_STREAM;
}

static FLAC__StreamDecoderWriteStatus on_write(const FLAC__StreamDecoder *d, const FLAC__Frame *f,
                                               const FLAC__int32 *const src[], void *p) {
    Ctx *c = p;
    unsigned n = f->header.blocksize, ch = f->header.channels;
    (void)d;
    if (c->len + (size_t)n * ch > c->cap) {
        c->cap = (c->len + (size_t)n * ch) * 2;
        c->pcm = realloc(c->pcm, c->cap * sizeof *c->pcm);
        if (!c->pcm) exit(1);
    }
    int32_t *out = c->pcm + c->len;
    if (ch == 2) {
        for (unsigned i = 0; i < n; i++) { out[2 * i] = src[0][i]; out[2 * i + 1] = src[1][i]; }
    } else {
        for (unsigned i = 0; i < n; i++)
            for (unsigned k = 0; k < ch; k++) out[i * ch + k] = src[k][i];
    }
    c->len += (size_t)n * ch;
    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}

static void on_meta(const FLAC__StreamDecoder *d, const FLAC__StreamMetadata *m, void *p) {
    Ctx *c = p;
    (void)d;
    if (m->type != FLAC__METADATA_TYPE_STREAMINFO) return;
    c->bits = m->data.stream_info.bits_per_sample;
    c->rate = m->data.stream_info.sample_rate;
    c->channels = m->data.stream_info.channels;
    c->cap = (size_t)m->data.stream_info.total_samples * c->channels;
    c->pcm = c->cap ? malloc(c->cap * sizeof *c->pcm) : NULL;
    if (c->cap && !c->pcm) exit(1);
}

static void on_error(const FLAC__StreamDecoder *d, FLAC__StreamDecoderErrorStatus s, void *p) {
    (void)d; (void)s;
    ((Ctx *)p)->failed = 1;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    uint8_t *data = malloc(size);
    if (!data || fread(data, 1, size, f) != (size_t)size) return 1;
    fclose(f);
    int reps = atoi(argv[2]);
    double best = 1e18;
    Ctx c = {0};
    for (int r = 0; r < (reps > 0 ? reps : 1); r++) {
        free(c.pcm);
        memset(&c, 0, sizeof c);
        c.data = data;
        c.size = size;
        double t = now_ms();
        FLAC__StreamDecoder *d = FLAC__stream_decoder_new();
        if (!d || FLAC__stream_decoder_init_stream(d, on_read, NULL, NULL, NULL, NULL, on_write, on_meta,
                                                   on_error, &c) != FLAC__STREAM_DECODER_INIT_STATUS_OK)
            return 1;
        int ok = FLAC__stream_decoder_process_until_end_of_stream(d);
        FLAC__stream_decoder_delete(d);
        t = now_ms() - t;
        if (!ok || c.failed) { fprintf(stderr, "decode failed\n"); return 1; }
        if (t < best) best = t;
    }
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < c.len; i++) h = (h ^ (uint32_t)c.pcm[i]) * 0x100000001b3ull;
    printf("%.1f ms  %u bit %u Hz %u ch  samples=%zu hash=%016llx\n", best, c.bits, c.rate, c.channels, c.len,
           (unsigned long long)h);
    return 0;
}
