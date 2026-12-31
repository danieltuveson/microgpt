#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <time.h>
#include <errno.h>

// #define FILE_LINE_COUNT 33000
// #define FILE_NAME "data/names.txt"
// #define FILE_LINE_COUNT 1600
// #define FILE_NAME "data/tale_of_two_cities_book_1_no_spaces.txt"
// #define FILE_LINE_COUNT 2010
// #define FILE_NAME "data/tale_of_two_cities_book_1.txt"
// #define FILE_LINE_COUNT 16109
// #define FILE_NAME "data/tale_of_two_cities.txt"
// #define FILE_LINE_COUNT 996
// #define FILE_NAME "data/amalg.bas"

typedef struct Value Value;

#define VALUE_NUM_CHILDREN 2

// Parameter parameters
#define N_EMBD          16     // embedding dimension
#define N_HEAD          4      // number of attention heads
#define N_LAYER         1      // number of layers
#define BLOCK_SIZE      16     // maximum sequence length
#define HEAD_DIM        (N_EMBD / N_HEAD) // dimension of each head
#define DEFAULT_STD     0.08
#define TEMPERATURE     0.5

#define VOCAB_SIZE_TARGET  28L // 500L
#define TOKENIZER_SAVE_FILE (FILE_NAME".tokens.bin")

// Training constants
#define LEARNING_RATE  0.01
#define BETA1          0.85
#define BETA2          0.99
#define EPS_ADAM       1e-8
#define NUM_STEPS      10

// This is basically a rough guess about how many values we will need to allocate
#define VALUES_MAX (10 * N_EMBD * N_HEAD * N_LAYER * BLOCK_SIZE * VOCAB_SIZE_TARGET)

typedef uint64_t Token;

struct Value {
    double data;
    double grad;
    double local_grads[VALUE_NUM_CHILDREN];
    Value *children[VALUE_NUM_CHILDREN];
};

// Array to store values in bump allocator
typedef struct {
    size_t value_mem_idx;
    Value *value_mem;
} Allocator;

Allocator allocator;

void allocator_init(void)
{
    allocator.value_mem_idx = 0;
    allocator.value_mem = calloc(VALUES_MAX, sizeof(*allocator.value_mem));
}

void allocator_free(void)
{
    free(allocator.value_mem);
}

size_t max_mem_usage = 0;

Value *value_alloc(void)
{
    if (allocator.value_mem_idx > max_mem_usage) max_mem_usage = allocator.value_mem_idx + 1;
    assert(allocator.value_mem_idx < VALUES_MAX);
    return allocator.value_mem + (allocator.value_mem_idx++);
}

void value_alloc_reset(void)
{
    allocator.value_mem_idx = 0;
}

typedef struct {
    unsigned int seed;
    double gauss_next;
} Random;

Random rng;

void random_init()
{
    rng.seed = time(NULL);
    srandom(rng.seed);
    rng.gauss_next = NAN;
}

double ran(void)
{
    return ((double)random()) / INT_MAX;
}

size_t readdocs(char **docs)
{

    FILE *f = fopen(FILE_NAME, "r");
    if (!f) {
        fprintf(stderr, strerror(errno));
        exit(1);
    }
    char *lineptr = NULL;
    size_t n;
    ssize_t sz;
    size_t i;
    size_t blanks = 0;
    for (i = 0; (sz = getline(&lineptr, &n, f)) != -1; i++) {
        assert(i + 1 <= FILE_LINE_COUNT);
        size_t len = strlen(lineptr);
        if (len > 0 && lineptr[len-1] == '\n') {
            lineptr[len-1] = '\0';
            len--;
        }
        if (len == 0) {
            free(lineptr);
            blanks++;
        } else {
            docs[i-blanks] = lineptr;
        }
        lineptr = NULL;
    }
    free(lineptr);
    fclose(f);
    if (i - blanks == 0) {
        fprintf(stderr, "blank document");
        exit(0);
    }
    return i - blanks;
}

void free_docs(size_t count, char **docs)
{
    for (size_t i = 0; i < count; i++) {
        free(docs[i]);
    }
}

void shuffle(size_t count, char **docs)
{
    for (size_t i = 0; i < count; i++) {
        size_t idx = random() % count;
        // if (idx < 4) printf("%ld\n", idx);
        if (idx == i) continue;
        char *tmp = docs[i];
        docs[i] = docs[idx];
        docs[idx] = tmp;
    }
}

typedef struct SetNode SetNode;

struct SetNode {
    uintptr_t element;
    uint64_t count;
    SetNode *left;
    SetNode *right;
};

typedef int (*SetCmp)(uintptr_t, SetNode *);

typedef struct {
    SetCmp cmp;
    SetNode *root;
} Set;

int set_default_cmp(uintptr_t element, SetNode *node)
{
    if (element < node->element) {
        return -1;
    } else if (element > node->element) {
        return 1;
    } else {
        return 0;
    }
}

Set *set_new(SetCmp cmp)// int cmp(uintptr_t, SetNode *))
{
    Set *set = malloc(sizeof(*set));
    if (cmp) {
        set->cmp = cmp;
    } else {
        set->cmp = set_default_cmp;
    }
    set->root = NULL;
    return set;
}

SetNode *set_node_add(SetNode *set_node, uintptr_t element, SetCmp cmp)
{
    if (!set_node) {
        set_node = malloc(sizeof(*set_node));
        set_node->element = element;
        set_node->left = NULL;
        set_node->right = NULL;
        return set_node;
    }
    if (cmp(element, set_node) < 0) {
        set_node->left = set_node_add(set_node->left, element, cmp);
    } else if (cmp(element, set_node) > 0) {
        set_node->right = set_node_add(set_node->right, element, cmp);
    }
    return set_node;
}

void set_add(Set *set, uintptr_t element)
{
    set->root = set_node_add(set->root, element, set->cmp);
}

uintptr_t set_node_lookup(SetNode *set_node, uintptr_t element, SetCmp cmp)
{
    if (!set_node) {
        return 0;
    } else if (cmp(element, set_node) < 0) {
        return set_node_lookup(set_node->left, element, cmp);
    } else if (cmp(element, set_node) > 0) {
        return set_node_lookup(set_node->right, element, cmp);
    } else {
        return set_node->element;
    }
}

uintptr_t set_lookup(Set *set, uintptr_t element)
{
    return set_node_lookup(set->root, element, set->cmp);
}

size_t set_node_size(SetNode *set_node)
{
    size_t count = 0;
    if (!set_node) {
        return count;
    }
    count += set_node_size(set_node->left);
    count += set_node_size(set_node->right);
    return count + 1;
}

size_t set_size(Set *set)
{
    return set_node_size(set->root);
}

void left_pad(int pad)
{
    for (int i = 0; i < pad; i++) printf(" ");
}

void set_node_print(SetNode *set_node, int pad)
{
    left_pad(pad);
    if (!set_node) {
        printf("<>\n");
        return;
    }
    printf("%lu:\n", set_node->element);
    pad += 2;
    set_node_print(set_node->left, pad);
    set_node_print(set_node->right, pad);
}

void set_print(Set *set)
{
    set_node_print(set->root, 0);
}

void set_node_free(SetNode *set_node)
{
    if (!set_node) {
        return;
    }
    set_node_free(set_node->left);
    set_node_free(set_node->right);
    free(set_node);
}

void set_free(Set *set)
{
    set_node_free(set->root);
    free(set);
}

typedef struct {
    char **vocab;
    Token BOS;
    size_t vocab_size;
} BytePairTokenizer;

typedef struct {
    long freq;
    char *left;
    char *right;
} BytePair;


int string_set_cmp(uintptr_t element, SetNode *node)
{
    char *str = (char *)element;
    char *node_str = (char *)node->element;
    return strcmp(str, node_str);
}

int byte_pair_set_cmp(uintptr_t element, SetNode *node)
{
    BytePair *pair = (BytePair *)element;
    BytePair *node_pair = (BytePair *)node->element;
    int cmp_left = strcmp(pair->left, node_pair->left);
    if (cmp_left != 0) {
        return cmp_left;
    }
    int cmp_right = strcmp(pair->right, node_pair->right);
    if (cmp_right != 0) {
        return cmp_right;
    }
    return 0;
}

size_t bpe_token_set_to_array(SetNode *set_node, char **vocab, size_t count)
{
    if (!set_node) return count;
    count = bpe_token_set_to_array(set_node->left, vocab, count);
    vocab[count++] = (char*)set_node->element;
    count = bpe_token_set_to_array(set_node->right, vocab, count);
    return count;
}

size_t build_pair_set(Set *set, char **vocab, uint64_t vocab_size, BytePair *mem)
{
    size_t mem_offset = 0;
    for (size_t i = vocab_size; i > 0; i--) {
        for (size_t j = vocab_size; j > 0; j--) {
            BytePair *bp = mem + mem_offset;
            bp->freq = 0;
            bp->left = vocab[i-1];
            bp->right = vocab[j-1];
            assert(!set_lookup(set, (uintptr_t)bp));
            mem_offset++;
            set_add(set, (uintptr_t)bp);
        }
    }
    return mem_offset;
}

void populate_pair_counts(Set *set, char **docs, size_t doc_count, size_t longest_pair_length)
{
    char *substr_left = malloc(longest_pair_length * 2 + 1);
    char *substr_right = malloc(longest_pair_length * 2 + 1);
    for (size_t i = 0; i < doc_count; i++) {
        size_t doc_len = strlen(docs[i]);
        for (size_t j = 0; j < doc_len && docs[i][j] != '\0'; j++) {
            for (size_t k = 1; k <= longest_pair_length; k++) {
                for (size_t pl = 1; pl <= k && (j + pl) < doc_len; pl++) {
                    memcpy(substr_left, docs[i] + j, pl);
                    substr_left[pl] = '\0';

                    memcpy(substr_right, docs[i] + j + pl, k + 1 - pl);
                    substr_right[k + 1 - pl] = '\0';
                    // if (longest_pair_length > 1) printf("looking at pair (%s, %s)\n", substr_left, substr_right);

                    BytePair bp;
                    bp.freq = 0;
                    bp.left = substr_left;
                    bp.right = substr_right;
                    BytePair *lookup = (BytePair *)set_lookup(set, (uintptr_t)&bp);
                    if (lookup) {
                        // printf("updated freq: %ld\n", lookup->freq);
                        lookup->freq++;
                    }
                }
            }
        }
    }
    free(substr_left);
    free(substr_right);
}

bool vocab_contains(char *left, char *right, char **vocab, size_t vocab_size)
{
    size_t left_len = strlen(left);
    size_t right_len = strlen(right);
    size_t new_len = left_len + right_len;
    char *combined = malloc(new_len + 1);
    combined[new_len] = '\0';
    strcpy(combined, left);
    strcat(combined, right);
    for (size_t i = 0; i < vocab_size; i++) {
        if (strcmp(vocab[i], combined) == 0) {
            free(combined);
            return true;
        }
    }
    free(combined);
    return false;
}

BytePair *get_most_common_pair(SetNode *set_node, BytePair *max, char **vocab, size_t vocab_size)
{
    if (!set_node) return max;

    BytePair *current = (BytePair *)set_node->element;
    if (current->freq > max->freq && !vocab_contains(current->left, current->right, vocab, vocab_size)) {
        max = current;
    }

    BytePair *left_max = get_most_common_pair(set_node->left, max, vocab, vocab_size);
    if (left_max->freq > max->freq && !vocab_contains(left_max->left, left_max->right, vocab, vocab_size)) {
        max = left_max;
    }

    BytePair *right_max = get_most_common_pair(set_node->right, max, vocab, vocab_size);
    if (right_max->freq > max->freq && !vocab_contains(right_max->left, right_max->right, vocab, vocab_size)) {
        max = right_max;
    }
    return max;
}

static int strlen_cmp(const void *p1, const void *p2)
{
    size_t len1 = strlen(*(const char **)p1);
    size_t len2 = strlen(*(const char **)p2);
    if (len1 > len2) {
        return -1;
    } else if (len1 < len2) {
        return 1;
    } else {
        return 0;
    }
}

char *bp_to_string(BytePair *bp, size_t *longest_pair_length)
{
    size_t left_len = strlen(bp->left);
    size_t right_len = strlen(bp->right);
    size_t new_len = left_len + right_len;
    char *str = malloc(new_len + 1);
    str[new_len] = '\0';
    if (new_len > *longest_pair_length) {
        *longest_pair_length = new_len;
    }
    strcpy(str, bp->left);
    strcat(str, bp->right);
    return str;
}

typedef enum {
    TE_NO_ERROR,
    TE_COULD_NOT_OPEN_SAVE_FILE,
    TE_MISMATCH_VOCAB_SIZE,
} TokenizerError;

TokenizerError bpe_tokenizer_save_to_file(BytePairTokenizer *tokenizer, char *file_name)
{
    FILE *f = fopen(file_name, "wb+");
    if (!f) {
        fprintf(stderr, "%s\n", strerror(errno));
        return TE_COULD_NOT_OPEN_SAVE_FILE;
    }
    uint64_t vocab_size = tokenizer->vocab_size;
    fwrite(&vocab_size, sizeof(vocab_size), 1, f);
    uint64_t longest_word_length = strlen(tokenizer->vocab[0]);
    fwrite(&longest_word_length, sizeof(longest_word_length), 1, f);
    for (size_t i = 0; i < tokenizer->vocab_size - 1; i++) {
        fwrite(tokenizer->vocab[i], sizeof(char), strlen(tokenizer->vocab[i]) + 1, f);
    }
    fclose(f);
    return TE_NO_ERROR;
}

TokenizerError bpe_tokenizer_init_from_save(BytePairTokenizer *tokenizer, char *file_name)
{
    FILE *f = fopen(file_name, "rb");
    if (!f) {
        fprintf(stderr, "%s\n", strerror(errno));
        return TE_COULD_NOT_OPEN_SAVE_FILE;
    }
    uint64_t vocab_size;
    fread(&vocab_size, sizeof(vocab_size), 1, f);
    if (vocab_size != VOCAB_SIZE_TARGET) {
        fprintf(stderr, "cached vocab size has target size of %lu tokens but we are targeting %lu tokens\n", vocab_size, VOCAB_SIZE_TARGET);
        return TE_MISMATCH_VOCAB_SIZE;
    }
    uint64_t longest_word_length;
    fread(&longest_word_length, sizeof(longest_word_length), 1, f);
    char **vocab = calloc(vocab_size, sizeof(*vocab));
    for (size_t i = 0; i < vocab_size - 1; i++) {
        char *str = calloc(longest_word_length + 1, sizeof(*str));
        for (size_t j = 0; j <= longest_word_length; j++) {
            assert(fread(str + j, sizeof(char), 1, f));
            if (str[j] == '\0') {
                break;
            }
        }
        vocab[i] = str;
    }
    tokenizer->vocab = vocab;
    tokenizer->BOS = vocab_size - 1;
    tokenizer->vocab_size = vocab_size;
    fclose(f);
    return TE_NO_ERROR;
}

void bpe_tokenizer_init(BytePairTokenizer *tokenizer, char **docs, size_t doc_count)
{
    TokenizerError res = bpe_tokenizer_init_from_save(tokenizer, TOKENIZER_SAVE_FILE);
    if (res == TE_NO_ERROR) {
        printf("loading tokenization from previous run\n");
        return;
    }
    Set *set = set_new(string_set_cmp);
    for (size_t i = 0; i < doc_count; i++) {
        for (size_t j = 0; docs[i][j] != '\0'; j++) {
            char *str = malloc(2);
            str[0] = docs[i][j];
            str[1] = '\0';
            if (set_lookup(set, (uintptr_t)str)) {
                free(str);
            } else {
                set_add(set, (uintptr_t)str);
            }
        }
    }
    size_t vocab_size = set_size(set);
    assert(vocab_size < VOCAB_SIZE_TARGET);
    static_assert(VOCAB_SIZE_TARGET < INT32_MAX);
    char **vocab = calloc(VOCAB_SIZE_TARGET, sizeof(*vocab));
    bpe_token_set_to_array(set->root, vocab, 0);
    set_free(set);
    size_t longest_pair_length = 1;
    printf("tokenizing input");
    for (size_t i = vocab_size; i < VOCAB_SIZE_TARGET - 1; i++) {
        printf(".");fflush(stdout);
        if (i % 100 == 0) printf("\n");
        size_t potential_pair_combos = vocab_size * vocab_size * longest_pair_length;
        Set *set = set_new(byte_pair_set_cmp);
        BytePair *mem = calloc(potential_pair_combos, sizeof(*mem));
        potential_pair_combos = build_pair_set(set, vocab, vocab_size, mem);
        populate_pair_counts(set, docs, doc_count, longest_pair_length);
        BytePair max = {
            .freq = 0,
            .left = "a",
            .right = "b",
        };
        max = *get_most_common_pair(set->root, &max, vocab, vocab_size);
        vocab[vocab_size++] = bp_to_string(&max, &longest_pair_length);
        free(mem);
        set_free(set);
    }
    printf("\n");
    qsort(vocab, vocab_size, sizeof(char *), strlen_cmp);
    tokenizer->vocab = vocab;
    tokenizer->BOS = vocab_size;
    tokenizer->vocab_size = vocab_size + 1;
    bpe_tokenizer_save_to_file(tokenizer, TOKENIZER_SAVE_FILE);
}

long bpe_tokenizer_index(BytePairTokenizer *tokenizer, char *str, size_t *chars_consumed)
{
    size_t input_len = strlen(str);
    for (size_t i = 0; i < tokenizer->vocab_size - 1; i++) {
        size_t word_len = strlen(tokenizer->vocab[i]);
        if (word_len > input_len) continue;
        if (memcmp(tokenizer->vocab[i], str, word_len) == 0) {
            *chars_consumed = strlen(tokenizer->vocab[i]);
            return (long)i;
        }
    }
    return -1;
}

Token *bpe_tokenize(BytePairTokenizer *tokenizer, char *input, size_t input_len)
{
    Token *tokens = calloc(input_len + 2, sizeof(*tokens));
    tokens[0] = tokenizer->BOS;
    size_t chars_consumed;
    for (size_t i = 0; i < input_len; i += chars_consumed) {
        long index = bpe_tokenizer_index(tokenizer, input + i, &chars_consumed);
        if (index < 0) {
            fprintf(stderr, "unknown character '%c'\n", input[i]);
            free(tokens);
            return NULL;
        }
        tokens[i+1] = (Token)index;
    }
    tokens[input_len - 1] = tokenizer->BOS;
    return tokens;
}

void bpe_tokenizer_clear(BytePairTokenizer *tokenizer)
{
    for (size_t i = 0; i < tokenizer->vocab_size - 1; i++) {
        free(tokenizer->vocab[i]);
    }
    free(tokenizer->vocab);
}


long read_file(char *file_name, char **contents)
{
    FILE *f = fopen(file_name, "r");
    if (!f) {
        fprintf(stderr, strerror(errno));
        return -1;
    }

    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }

    long size = ftell(f);
    rewind(f);
    *contents = calloc(size + 1, sizeof(**contents));

    int c;
    for (long i = 0; (c = fgetc(f)) != -1; i++) {
        (*contents)[i] = c;
    }
    fclose(f);
    return size;
}

/*
typedef struct {
    Set *set;
    uint8_t *array;
    Token BOS;
    size_t vocab_size;
} Tokenizer;

size_t token_set_to_array(SetNode *set_node, uint8_t *array, size_t count)
{
    if (!set_node) return count;
    count = token_set_to_array(set_node->left, array, count);
    array[count++] = set_node->element;
    count = token_set_to_array(set_node->right, array, count);
    return count;
}

void tokenizer_init(Tokenizer *tokenizer, size_t count, char **docs)
{
    Set *set = set_new(NULL);
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; docs[i][j] != '\0' && docs[i][j] != '\n'; j++) {
            set_add(set, docs[i][j]);
        }
    }
    size_t len = set_size(set);
    uint8_t *array = calloc(len, sizeof(*array));
    token_set_to_array(set->root, array, 0);
    // for (int i = 0; i < len; i++) {
    //     printf("array[%d]:%c\n", i, array[i]);
    // }

    tokenizer->set = set;
    tokenizer->array = array;
    tokenizer->BOS = len;
    tokenizer->vocab_size = len + 1;
    // set_print(set, 0);
    // for (size_t i = 0; i < len; i++) printf("%u,", array[i]);
}

int tokenizer_cmp(const void *a_ptr, const void *b_ptr)
{
    uint8_t a, b;
    a = *(uint8_t*)a_ptr;
    b = *(uint8_t*)b_ptr;
    return a - b;
}

size_t tokenizer_index(Tokenizer *tokenizer, uint8_t c)
{
    uint8_t *res = (uint8_t*)bsearch(&c, tokenizer->array, tokenizer->vocab_size-1,
            sizeof(uint8_t), tokenizer_cmp);
    return res - tokenizer->array;
}

uint8_t *tokenize(Tokenizer *tokenizer, char *doc, size_t doc_len)
{
    uint8_t *tokens = calloc(doc_len + 2, sizeof(*tokens));
    tokens[0] = tokenizer->BOS;
    for (size_t i = 0; i < doc_len; i++) {
        tokens[i+1] = tokenizer_index(tokenizer, doc[i]);
        // printf("doc[%d]:%c;token[%d]:%d\n",i,doc[i],i+1,tokens[i+1]);
    }
    tokens[doc_len - 1] = tokenizer->BOS;
    return tokens;
}

void tokenizer_clear(Tokenizer *tokenizer)
{
    set_free(tokenizer->set);
    free(tokenizer->array);
}
*/

void value_print(Value *value, int depth)
{
    if (!value) return;
    left_pad(depth);
    printf("%f:%f\n", value->data, value->grad);
    depth += 2;
    if (value->children[0]) {
        left_pad(depth);
        printf("%f:\n",value->local_grads[0]);
        left_pad(depth);
        value_print(value->children[0], depth+2);
    }
    if (value->children[1]) {
        left_pad(depth);
        printf("%f:\n",value->local_grads[1]);
        left_pad(depth);
        value_print(value->children[1], depth+2);
    }
}

Value *value_new(double data)
{
    Value *value = value_alloc();
    value->data = data;
    value->grad = 0;
    value->children[0] = NULL;
    value->children[1] = NULL;
    value->local_grads[0] = NAN;
    value->local_grads[1] = NAN;
    return value;
}

Value *value_add(Value *val1, Value *val2)
{
    Value *value = value_new(val1->data + val2->data);
    value->children[0] = val1;
    value->children[1] = val2;
    value->local_grads[0] = 1;
    value->local_grads[1] = 1;
    return value;
}

Value *value_mul(Value *val1, Value *val2)
{
    Value *value = value_new(val1->data * val2->data);
    value->children[0] = val1;
    value->children[1] = val2;
    value->local_grads[0] = val2->data;
    value->local_grads[1] = val1->data;
    return value;
}

Value *value_pow(Value *base, Value *exp)
{
    Value *value = value_new(pow(base->data, exp->data));
    value->children[0] = base;
    value->children[1] = NULL;
    value->local_grads[0] = exp->data * pow(base->data, exp->data-1);
    value->local_grads[1] = NAN;
    return value;
}

Value *value_log(Value *val)
{
    Value *value = value_new(log(val->data));
    value->children[0] = val;
    value->children[1] = NULL;
    value->local_grads[0] = 1.0 / val->data;
    value->local_grads[1] = NAN;
    return value;
}

Value *value_exp(Value *val)
{
    Value *value = value_new(exp(val->data));
    value->children[0] = val;
    value->children[1] = NULL;
    value->local_grads[0] = exp(val->data);
    value->local_grads[1] = NAN;
    return value;
}

Value *value_relu(Value *val)
{
    Value *value = value_new(val->data > 0 ? val->data : 0);
    value->children[0] = val;
    value->children[1] = NULL;
    value->local_grads[0] = (double)(val->data > 0);
    value->local_grads[1] = NAN;
    return value;
}

Value *value_neg(Value *val)
{
    Value *minus_one = value_new(-1.0);
    return value_mul(val, minus_one);
}

Value *value_sub(Value *val1, Value *val2)
{
    return value_add(val1, value_neg(val2));
}

Value *value_div(Value *val1, Value *val2)
{
    Value *minus_one = value_new(-1.0);
    Value *one_over_val2 = value_pow(val2, minus_one);
    return value_mul(val1, one_over_val2);
}

typedef struct {
    size_t len;
    Value **array;
} Vector;

Vector *vector_new(size_t len)
{
    Vector *vector = malloc(sizeof(*vector));
    vector->len = len;
    vector->array = calloc(len, sizeof(*vector->array));
    return vector;
}

// Vector *vector_slice(Vector *src, size_t start, size_t stop)
// {
//     assert(stop <= src->len);
//     size_t new_len = stop - start;
//     Vector *dest = vector_new(new_len);
//     memcpy(dest->array, src->array + start, sizeof(*dest->array) * new_len);
// }

void vector_free(Vector *vector)
{
    free(vector->array);
    free(vector);
}

Vector *vector_clone(Vector *vector)
{
    Vector *new = vector_new(vector->len);
    for (size_t i = 0; i < vector->len; i++) {
        new->array[i] = vector->array[i];
    }
    return new;
}

void build_topo(Vector *topo, Set *visited, Value *v)
{
    if (!set_lookup(visited, (uintptr_t)v)) {
        set_add(visited, (uintptr_t)v);
        for (int i = 0; i < VALUE_NUM_CHILDREN; i++) {
            if (v->children[i]) {
                build_topo(topo, visited, v->children[i]);
            }
        }
        assert(topo->len < allocator.value_mem_idx);
        topo->array[topo->len++] = v;
    }
}

void backward(Value *value)
{
    if (!value) return;
    Vector topo = {
        .len = 0,
        .array = calloc(allocator.value_mem_idx, sizeof(Value *)),
    };
    Set *visited = set_new(NULL);
    build_topo(&topo, visited, value);
    value->grad = 1;
    assert(topo.len > 0);
    for (int i = topo.len - 1; i >= 0; i--) {
        Value *v = topo.array[i];
        for (int j = 0; j < VALUE_NUM_CHILDREN; j++) {
            if (v->children[j]) {
                v->children[j]->grad += v->local_grads[j] * v->grad;
            }
        }
    }
    set_free(visited);
    free(topo.array);
}

// Port of python random.gauss function
double gauss(double sigma)
{
    double z = rng.gauss_next;
    rng.gauss_next = NAN;
    if (isnan(z)) {
        double x2pi = ran() * 2 * M_PI;
        double g2rad = sqrt(-2.0 * log(1.0 - ran()));
        z = cos(x2pi) * g2rad;
        rng.gauss_next = sin(x2pi) * g2rad;
    }
    return z * sigma;
}

typedef struct {
    size_t nrows;
    Vector *rows;
} Matrix;

Matrix *matrix_new(size_t nout, size_t nin)
{
    Matrix *matrix = malloc(sizeof(*matrix));
    matrix->nrows = nout;
    matrix->rows = calloc(nout, sizeof(*matrix->rows));
    for (size_t i = 0; i < nout; i++) {
        matrix->rows[i].len = nin;
        matrix->rows[i].array = calloc(nin, sizeof(*matrix->rows[i].array));
        for (size_t j = 0; j < nin; j++) {
            matrix->rows[i].array[j] = value_new(gauss(DEFAULT_STD));
        }
    }
    return matrix;
}

void matrix_free(Matrix *matrix)
{
    for (size_t i = 0; i < matrix->nrows; i++) {
        free(matrix->rows[i].array);
    }
    free(matrix->rows);
    free(matrix);
}

void matrix_print(Matrix *matrix)
{
    for (size_t i = 0; i < matrix->nrows; i++) {
        printf("| ");
        for (size_t j = 0; j < matrix->rows[i].len; j++) {
            printf("%-12lf", matrix->rows[i].array[j]->data);
        }
        printf(" |\n");
    }
}

typedef struct {
    Matrix *attn_wq;
    Matrix *attn_wk;
    Matrix *attn_wv;
    Matrix *attn_wo;
    Matrix *mlp_fc1;
    Matrix *mlp_fc2;
} Layer;

typedef struct {
    Matrix *wte;
    Matrix *wpe;
    Matrix *lm_head;
    Layer layer[N_LAYER];
} State;

typedef struct {
    State state_dict;
    size_t len;
    Value *values;
} Parameters;

void state_init(State *state_dict, size_t vocab_size)
{
    state_dict->wte = matrix_new(vocab_size, N_EMBD);
    state_dict->wpe = matrix_new(BLOCK_SIZE, N_EMBD);
    state_dict->lm_head = matrix_new(vocab_size, N_EMBD);
    for (int i = 0; i < N_LAYER; i++) {
        state_dict->layer[i].attn_wq = matrix_new(N_EMBD, N_EMBD);
        state_dict->layer[i].attn_wk = matrix_new(N_EMBD, N_EMBD);
        state_dict->layer[i].attn_wv = matrix_new(N_EMBD, N_EMBD);
        state_dict->layer[i].attn_wo = matrix_new(N_EMBD, N_EMBD);
        state_dict->layer[i].mlp_fc1 = matrix_new(4 * N_EMBD, N_EMBD);
        state_dict->layer[i].mlp_fc2 = matrix_new(N_EMBD, 4 * N_EMBD);
    }
}

void state_free(State *state_dict)
{
    matrix_free(state_dict->wte);
    matrix_free(state_dict->wpe);
    matrix_free(state_dict->lm_head);
    for (int i = 0; i < N_LAYER; i++) {
        matrix_free(state_dict->layer[i].attn_wq);
        matrix_free(state_dict->layer[i].attn_wk);
        matrix_free(state_dict->layer[i].attn_wv);
        matrix_free(state_dict->layer[i].attn_wo);
        matrix_free(state_dict->layer[i].mlp_fc1);
        matrix_free(state_dict->layer[i].mlp_fc2);
    }
}

void params_init(Parameters *params, size_t vocab_size)
{
    size_t start = allocator.value_mem_idx;
    state_init(&params->state_dict, vocab_size);
    size_t stop = allocator.value_mem_idx;
    params->len = stop - start;
    params->values = allocator.value_mem + start;
    printf("num params: %lu\n", params->len);
    // for (size_t i = 0; i < 10; i++) {//params->len; i++) {
    //     printf("params->values[%lf]",params->values[i].data);
    // }
}

void params_free(Parameters *params)
{
    state_free(&params->state_dict);
}

Vector *linear(Vector *x, Matrix *w)
{
    Vector *vector = vector_new(w->nrows);
    for (size_t i = 0; i < w->nrows; i++) {
        Vector *wo = w->rows + i;
        vector->array[i] = value_new(0.0);
        for (size_t j = 0; j < wo->len; j++) {
            vector->array[i] = value_add(vector->array[i], value_mul(wo->array[j], x->array[j]));
        }
    }
    return vector;
}

Vector *softmax(Vector *logits)
{
    Value *max = NULL;
    for (size_t i = 0; i < logits->len; i++) {
        Value *val = logits->array[i];
        if (!max || val->data > max->data) {
            max = val;
        }
    }
    Vector *vector = vector_new(logits->len);
    Value *total = value_new(0.0);
    for (size_t i = 0; i < logits->len; i++) {
        Value *val = logits->array[i];
        vector->array[i] = value_exp(value_sub(val, max));
        total = value_add(total, vector->array[i]);
    }
    for (size_t i = 0; i < vector->len; i++) {
        Value *val = vector->array[i];
        vector->array[i] = value_div(val, total);
    }
    return vector;
}

Vector *rmsnorm(Vector *x)
{
    Value *ms = value_new(0.0);
    for (size_t i = 0; i < x->len; i++) {
        ms = value_add(ms, value_mul(x->array[i], x->array[i]));
    }
    ms = value_div(ms, value_new(x->len));
    Value *scale = value_pow(value_add(ms, value_new(1e-5)), value_new(-0.5));
    Vector *vector = vector_new(x->len);
    for (size_t i = 0; i < vector->len; i++) {
        vector->array[i] = value_mul(x->array[i], scale);
    }
    return vector;
}

typedef struct {
    size_t count;
    Vector *key[BLOCK_SIZE];
    Vector *value[BLOCK_SIZE];
} Cache;

void cache_append(Cache *cache, size_t index, Vector *key, Vector *value)
{
    cache[index].key[cache[index].count] = key;
    cache[index].value[cache[index].count] = value;
    cache[index].count++;
}

void cache_clear(Cache *cache)
{
    for (size_t i = 0; i < N_LAYER; i++) {
        for (size_t j = 0; j < cache[i].count; j++) {
            vector_free(cache[i].key[j]);
            vector_free(cache[i].value[j]);
        }
    }
}

Vector *gpt(State *state_dict, uint8_t token_id, size_t pos_id, Cache *cache)
{
    Vector *tok_emb, *pos_emb, *tmp;
    Vector *x, *q, *k, *v, *x_residual, *x_attn;
    // matrix_print(state_dict->wte);
    tok_emb = state_dict->wte->rows + token_id;
    pos_emb = state_dict->wpe->rows + pos_id;

    tmp = vector_new(tok_emb->len);
    for (size_t i = 0; i < tmp->len; i++) {
        tmp->array[i] = value_add(tok_emb->array[i], pos_emb->array[i]);
    }
    x = rmsnorm(tmp);
    vector_free(tmp);
    for (size_t li = 0; li < N_LAYER; li++) {

        // Multi-head attention block
        x_residual = vector_clone(x);
        vector_free(x);
        x = rmsnorm(x_residual);
        q = linear(x, state_dict->layer[li].attn_wq);
        k = linear(x, state_dict->layer[li].attn_wk);
        v = linear(x, state_dict->layer[li].attn_wv);
        vector_free(x);
        cache_append(cache, li, k, v);
        x_attn = vector_new(state_dict->layer[li].attn_wo->nrows);
        size_t x_attn_index = 0;
        size_t sense_check = 0;
        for (size_t h = 0; h < N_HEAD; h++) {
            Vector *attn_logits, *attn_weights;
            size_t hs = h * HEAD_DIM;
            attn_logits = vector_new(cache[li].count);
            for (size_t t = 0; t < cache[li].count; t++) {
                Value *sum = value_new(0.0);
                for (size_t j = 0; j < HEAD_DIM; j++) {
                    sum = value_add(sum, value_mul(q->array[j + hs], k->array[j + hs]));
                }
                sum = value_div(sum, value_new(pow(HEAD_DIM, 0.5)));
                attn_logits->array[t] = sum;
            }
            attn_weights = softmax(attn_logits);
            for (size_t j = 0; j < HEAD_DIM; j++) {
                Value *sum = value_new(0.0);
                for (size_t t = 0; t < cache[li].count; t++) {
                    sum = value_add(sum, value_mul(attn_weights->array[t], v->array[j+hs]));
                }
                sense_check++;
                x_attn->array[x_attn_index++] = sum;
            }
            vector_free(attn_weights);
            vector_free(attn_logits);
        }
        x = linear(x_attn, state_dict->layer[li].attn_wo);
        tmp = vector_new(x->len);
        for (size_t i = 0; i < tmp->len; i++) {
            tmp->array[i] = value_add(x->array[i], x_residual->array[i]);
        }
        vector_free(x_residual);
        vector_free(x);

        // MLP block
        x_residual = vector_clone(tmp);
        x = rmsnorm(tmp);
        vector_free(tmp);
        tmp = linear(x, state_dict->layer[li].mlp_fc1);
        vector_free(x);
        x = vector_new(tmp->len);
        for (size_t i = 0; i < x->len; i++) {
            x->array[i] = value_relu(tmp->array[i]);
        }
        vector_free(tmp);
        tmp = linear(x, state_dict->layer[li].mlp_fc2);
        vector_free(x);
        x = vector_new(tmp->len);
        for (size_t i = 0; i < x->len; i++) {
            x->array[i] = value_add(tmp->array[i], x_residual->array[i]);
        }
        vector_free(tmp);
        vector_free(q);
        vector_free(x_residual);
        vector_free(x_attn);
    }

    Vector *logits = linear(x, state_dict->lm_head);
    vector_free(x);
    return logits;
}

int train(Parameters *params, BytePairTokenizer *tokenizer, size_t doc_count, char **docs)
{
    double *m = calloc(params->len, sizeof(*m));
    double *v = calloc(params->len, sizeof(*v));
    for (size_t step = 0; step < NUM_STEPS; step++) {
        size_t mem_start = allocator.value_mem_idx;
        char *doc = docs[step % doc_count];
        size_t doc_len = strlen(doc);
        Token *tokens = bpe_tokenize(tokenizer, doc, doc_len); 
        if (!tokens) {
            free(m);
            free(v);
            allocator.value_mem_idx = mem_start;
            return 0;
        }
        size_t n = doc_len - 1 > BLOCK_SIZE ? BLOCK_SIZE : doc_len - 1;
        Cache cache[N_LAYER] = {0};
        Value *loss = value_new(0.0);
        for (size_t pos_id = 0; pos_id < n; pos_id++) {
            uint8_t token_id = tokens[pos_id];
            uint8_t target_id = tokens[pos_id + 1];
            Vector *logits = gpt(&params->state_dict, token_id, pos_id, cache);
            Vector *probs = softmax(logits);
            Value *loss_t = value_neg(value_log(probs->array[target_id]));
            loss = value_add(loss, loss_t);
            vector_free(probs);
            vector_free(logits);
        }
        loss = value_mul(value_new(1.0 / (double)n), loss);
        backward(loss);
        double lr_t = LEARNING_RATE * (1.0 - ((double)step) / (double)NUM_STEPS);
        for (size_t i = 0; i < params->len; i++) {
            Value *p = params->values + i;
            m[i] = BETA1 * m[i] + (1.0 - BETA1) * p->grad;
            v[i] = BETA2 * v[i] + (1.0 - BETA2) * pow(p->grad, 2.0);
            double m_hat = m[i] / (1.0 - pow(BETA1, (step + 1.0)));
            double v_hat = v[i] / (1.0 - pow(BETA2, (step + 1.0)));
            p->data -= lr_t * m_hat / (pow(v_hat, 0.5) + EPS_ADAM);
            p->data -= lr_t * p->grad;
            p->grad = 0;
        }
        printf("step %4ld / %4d | loss %4f\r", step+1, NUM_STEPS, loss->data);
        fflush(stdout);
        cache_clear(cache);
        free(tokens);
        allocator.value_mem_idx = mem_start;
    }
    printf("\n");
    free(m);
    free(v);
    return 1;
}

size_t random_choice(size_t vocab_size, Vector *weights)
{
    assert(vocab_size == weights->len);
    double sum = 0.0;
    double *cum_weights = calloc(vocab_size, sizeof(double));
    for (size_t i = 0; i < weights->len; i++) {
        sum += weights->array[i]->data;
        cum_weights[i] = sum;
        // printf("cum_weights[%lu]=%lf\n", i, cum_weights[i]);
    }
    double total = cum_weights[vocab_size-1];
    double r = ran() * total;
    size_t index = 0;
    for (; index < vocab_size; index++) {
        if (r <= cum_weights[index]) {
            break;
        }
    }
    // printf("r = %lf, index=%lu\n", r, index);
    free(cum_weights);
    return index;
}

void inference(Parameters *params, BytePairTokenizer *tokenizer)
{
    Value *v_temp = value_new(TEMPERATURE);
    printf("\n--- start of inference ---\n");
    for (size_t sample_idx = 0; sample_idx < 20; sample_idx++) {
        size_t mem_start = allocator.value_mem_idx;
        Cache cache[N_LAYER] = {0};
        Token token_id = tokenizer->BOS;
        char *sample[BLOCK_SIZE+1] = {0};
        printf("sample %2ld:", sample_idx+1);
        fflush(stdout);
        for (size_t pos_id = 0; pos_id < BLOCK_SIZE; pos_id++) {
            Vector *logits = gpt(&params->state_dict, token_id, pos_id, cache);
            Vector *logits_temp = vector_new(logits->len);
            for (size_t i = 0; i < logits_temp->len; i++) {
                logits_temp->array[i] = value_div(logits->array[i], v_temp);
            }
            Vector *probs = softmax(logits_temp);
            token_id = random_choice(tokenizer->vocab_size, probs);
            vector_free(logits);
            vector_free(logits_temp);
            vector_free(probs);

            // printf("token[%d]: %c", token_id, tokenizer->vocab[token_id]);
            if (token_id == tokenizer->BOS) {
                break;
            }
            sample[pos_id] = tokenizer->vocab[token_id];
            printf("%s", sample[pos_id]);
            fflush(stdout);
        }
        printf("\n");
        cache_clear(cache);
        allocator.value_mem_idx = mem_start;
    }
}

int do_everything()
{
    allocator_init();
    random_init();

    // Tokenize
    char **docs = calloc(FILE_LINE_COUNT, sizeof(char*));
    size_t count = readdocs(docs);
    assert(count > 0);
    shuffle(count, docs);

    BytePairTokenizer tokenizer;
    bpe_tokenizer_init(&tokenizer, docs, count);

    // Init parameters
    Parameters params;
    params_init(&params, tokenizer.vocab_size);

    // GPT
    int ret = train(&params, &tokenizer, count, docs);
    if (ret) {
        inference(&params, &tokenizer);
    }

    free_docs(count, docs);
    free(docs);
    // free(text);
    bpe_tokenizer_clear(&tokenizer);
    params_free(&params);
    allocator_free();
    return !ret;
}

int main(void)
{
    do_everything();
}
