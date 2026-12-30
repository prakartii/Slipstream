/*
 * Reference dumper. Includes llama2.c's run.c unchanged and records, for greedy
 * decoding, the token ids and the raw logits at every position, so that the Go
 * implementation can be compared against it.
 *
 * Usage: dump <checkpoint> <tokenizer> <prompts.txt> <steps> <outdir>
 *
 * prompts.txt holds one prompt per line; "\n" in a line stands for a newline.
 * For prompt i it writes <outdir>/prompt<i>.ids (the encoded prompt on the first
 * line, the greedy continuation on the second) and <outdir>/prompt<i>.logits
 * (vocab_size float32 per position).
 */
#define main llama2c_main
#include "run.c"
#undef main

static void unescape(char *s) {
    char *w = s;
    for (char *r = s; *r; r++) {
        if (*r == '\r' || *r == '\n') continue;
        if (r[0] == '\\' && r[1] == 'n') { *w++ = '\n'; r++; continue; }
        *w++ = *r;
    }
    *w = '\0';
}

static int greedy(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[best]) best = i;
    return best;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s checkpoint tokenizer prompts steps outdir\n", argv[0]);
        return 2;
    }
    Transformer t;
    build_transformer(&t, argv[1]);
    Tokenizer tok;
    build_tokenizer(&tok, argv[2], t.config.vocab_size);
    int steps = atoi(argv[4]);

    FILE *prompts = fopen(argv[3], "rb");
    if (!prompts) { perror(argv[3]); return 1; }
    static char line[4096];
    for (int p = 0; fgets(line, sizeof line, prompts); p++) {
        unescape(line);
        int *ids = malloc((strlen(line) + 3) * sizeof(int));
        int n = 0;
        encode(&tok, line, 1, 0, ids, &n);

        char path[1024];
        snprintf(path, sizeof path, "%s/prompt%d.ids", argv[5], p);
        FILE *fi = fopen(path, "wb");
        snprintf(path, sizeof path, "%s/prompt%d.logits", argv[5], p);
        FILE *fl = fopen(path, "wb");
        if (!fi || !fl) { perror(path); return 1; }
        for (int i = 0; i < n; i++) fprintf(fi, "%d ", ids[i]);
        fprintf(fi, "\n");

        int total = n - 1 + steps;
        if (total > t.config.seq_len) total = t.config.seq_len;
        int token = ids[0];
        for (int pos = 0; pos < total; pos++) {
            float *logits = forward(&t, token, pos);
            fwrite(logits, sizeof(float), t.config.vocab_size, fl);
            if (pos < n - 1) {
                token = ids[pos + 1];
            } else {
                token = greedy(logits, t.config.vocab_size);
                fprintf(fi, "%d ", token);
            }
        }
        fprintf(fi, "\n");
        fclose(fi);
        fclose(fl);
        free(ids);
    }
    fclose(prompts);
    free_tokenizer(&tok);
    free_transformer(&t);
    return 0;
}
