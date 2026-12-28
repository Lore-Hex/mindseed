/* SPDX-License-Identifier: Apache-2.0
 * Tiny next-byte network: eight position-specific embeddings, tanh, softmax.
 * Train and predict in RAM. This is a fallback demonstration, not MS-50M.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { CONTEXT = 8, HIDDEN = 32, VOCAB = 256, LIMIT = 65536 };
static float embed[CONTEXT][VOCAB][HIDDEN], out[VOCAB][HIDDEN];
static unsigned char context[CONTEXT], text[LIMIT];

static float init(void) {
    static unsigned state = 42;
    state = (1664525u * state + 1013904223u) & 0xffffffffu;
    return ((float)(state >> 16) / 65536.0f - 0.5f) * 0.2f;
}

static void append(unsigned char byte) {
    memmove(context, context+1, CONTEXT-1);
    context[CONTEXT-1] = byte;
}

static int step(int target, double *loss) {
    float h[HIDDEN], dh[HIDDEN] = {0}, p[VOCAB], total = 0;
    int best = 0;
    for (int j = 0; j < HIDDEN; j++) {
        float sum = 0;
        for (int k = 0; k < CONTEXT; k++) sum += embed[k][context[k]][j];
        h[j] = tanhf(sum);
    }
    for (int i = 0; i < VOCAB; i++) {
        float sum = 0;
        for (int j = 0; j < HIDDEN; j++) sum += out[i][j] * h[j];
        p[i] = sum;
        if (sum > p[best]) best = i;
    }
    if (target < 0) return best;

    float largest = p[best];
    for (int i = 0; i < VOCAB; i++) {
        p[i] = expf(p[i] - largest);
        total += p[i];
    }
    *loss -= log(p[target] / total);
    for (int i = 0; i < VOCAB; i++) {
        float delta = 0.06f * (p[i] / total - (i == target));
        for (int j = 0; j < HIDDEN; j++) {
            dh[j] += delta * out[i][j];
            out[i][j] -= delta * h[j];
        }
    }
    for (int j = 0; j < HIDDEN; j++)
        for (int k = 0; k < CONTEXT; k++)
            embed[k][context[k]][j] -= dh[j] * (1 - h[j] * h[j]);
    return best;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fputs("Usage: train \"prompt\" < training.txt\n", stderr);
        return 2;
    }
    size_t n = fread(text, 1, LIMIT, stdin);
    if (!n || fgetc(stdin) != EOF || ferror(stdin)) {
        fputs("Expected 1 to 65536 bytes on stdin\n", stderr);
        return 2;
    }
    for (int i = 0; i < VOCAB; i++)
        for (int j = 0; j < HIDDEN; j++) out[i][j] = init();
    for (int epoch = 0; epoch < 12; epoch++) {
        double loss = 0;
        memset(context, 0, sizeof context);
        for (size_t i = 0; i < n; i++) {
            step(text[i], &loss);
            append(text[i]);
        }
        if (!isfinite(loss)) return 1;
        if (epoch == 0 || epoch == 11) fprintf(stderr, "nats/byte %.5f\n", loss/n);
    }
    memset(context, 0, sizeof context);
    for (const char *p = argv[1]; *p; p++) append((unsigned char)*p);
    for (int i = 0; i < 80; i++) {
        int c = step(-1, NULL);
        if (c < 32 || c >= 127) break;
        putchar(c);
        append((unsigned char)c);
    }
    putchar('\n');
    return 0;
}
