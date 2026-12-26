#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <time.h>

#define INIT_LINE_SIZE 5
#define FILE_LINE_COUNT 33000
#define FILE_NAME "names.txt"

// This is basically a rough guess about how many values we will need to allocate
#define VALUES_MAX 20000000
typedef struct Value Value;

#define VALUE_NUM_CHILDREN 2

// Parameter parameters
#define N_EMBD 16     // embedding dimension
#define N_HEAD 4      // number of attention heads
#define N_LAYER 1     // number of layers
#define BLOCK_SIZE 16 // maximum sequence length
#define HEAD_DIM (N_EMBD / N_HEAD) // dimension of each head
#define DEFAULT_STD 0.08
#define TEMPERATURE 0.5

// Training constants
#define LEARNING_RATE 0.01
#define BETA1 0.85
#define BETA2 0.99
#define EPS_ADAM 1e-8
// #define NUM_STEPS 1000
// #define NUM_STEPS 300
#define NUM_STEPS 30

typedef uint64_t Token;

struct Value {
    double data;
    double grad;
    Value *children[VALUE_NUM_CHILDREN];
    double local_grads[VALUE_NUM_CHILDREN];
};

// Array to store values in bump allocator
size_t value_mem_idx = 0;
Value value_mem[VALUES_MAX];

Value *value_alloc(void)
{
    assert(value_mem_idx < VALUES_MAX);
    return value_mem + (value_mem_idx++);
}

void value_alloc_reset(void)
{
    value_mem_idx = 0;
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
    char *lineptr = NULL;
    size_t n;
    ssize_t sz;
    size_t i;
    for (i = 0; (sz = getline(&lineptr, &n, f)) != -1; i++) {
        assert(i + 1 <= FILE_LINE_COUNT);
        docs[i] = lineptr;
        lineptr = NULL;
    }
    free(lineptr);
    fclose(f);
    return i;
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

typedef struct Set Set;

struct Set {
    uintptr_t element;
    Set *left;
    Set *right;
};

Set *set_add(Set *set, uintptr_t element)
{
    if (!set) {
        set = malloc(sizeof(*set));
        set->element = element;
        set->left = NULL;
        set->right = NULL;
        return set;
    }
    if (element < set->element) {
        set->left = set_add(set->left, element);
    } else if (element > set->element) {
        set->right = set_add(set->right, element);
    }
    return set;
}

bool set_contains(Set *set, uintptr_t element)
{
    if (!set) {
        return false;
    } else if (set->element == element) {
        return true;
    } else if (element < set->element) {
        return set_contains(set->left, element);
    } else {
        return set_contains(set->right, element);
    }
}

size_t set_size(Set *set)
{
    size_t count = 0;
    if (!set) {
        return count;
    }
    count += set_size(set->left);
    count += set_size(set->right);
    return count + 1;
}

void left_pad(int pad)
{
    for (int i = 0; i < pad; i++) printf(" ");
}

void set_print(Set *set, int pad)
{
    left_pad(pad);
    if (!set) {
        printf("<>\n");
        return;
    }
    printf("%lu:\n", set->element);
    pad += 2;
    set_print(set->left, pad);
    set_print(set->right, pad);
}

void set_free(Set *set)
{
    if (!set) {
        return;
    }
    set_free(set->left);
    set_free(set->right);
    free(set);
}

typedef struct {
    Set *set;
    uint8_t *array;
    Token BOS;
    size_t vocab_size;
} Tokenizer;

size_t token_set_to_array(Set *set, uint8_t *array, size_t count)
{
    if (!set) return count;
    count = token_set_to_array(set->left, array, count);
    array[count++] = set->element;
    count = token_set_to_array(set->right, array, count);
    return count;
}

void tokenize_init(Tokenizer *tokenizer, size_t count, char **docs)
{
    Set *set = NULL;
    for (size_t i = 0; i < count; i++) {
        for (size_t j = 0; docs[i][j] != '\0' && docs[i][j] != '\n'; j++) {
            set = set_add(set, docs[i][j]);
        }
    }
    size_t len = set_size(set);
    uint8_t *array = calloc(len, sizeof(*array));
    token_set_to_array(set, array, 0);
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

Set *build_topo(Vector *topo, Set *visited, Value *v)
{
    if (!set_contains(visited, (uintptr_t)v)) {
        visited = set_add(visited, (uintptr_t)v);
        for (int i = 0; i < VALUE_NUM_CHILDREN; i++) {
            if (v->children[i]) {
                visited = build_topo(topo, visited, v->children[i]);
            }
        }
        assert(topo->len < value_mem_idx);
        topo->array[topo->len++] = v;
    }
    return visited;
}

void backward(Value *value)
{
    if (!value) return;
    Vector topo = {
        .len = 0,
        .array = calloc(value_mem_idx, sizeof(Value *)),
    };
    Set *visited = build_topo(&topo, NULL, value);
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
    size_t start = value_mem_idx;
    state_init(&params->state_dict, vocab_size);
    size_t stop = value_mem_idx;
    params->len = stop - start;
    params->values = value_mem + start;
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
        assert(0.0 <= vector->array[i]->data);
        assert(vector->array[i]->data <= 1.0);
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

void train(Parameters *params, Tokenizer *tokenizer, size_t doc_count, char **docs)
{
    double *m = calloc(params->len, sizeof(*m));
    double *v = calloc(params->len, sizeof(*v));
    for (size_t step = 0; step < NUM_STEPS; step++) {
        char *doc = docs[step % doc_count];
        size_t doc_len = strlen(doc);
        uint8_t *tokens = tokenize(tokenizer, doc, doc_len); 
        size_t n = doc_len - 1 > BLOCK_SIZE ? BLOCK_SIZE : doc_len - 1;
        Cache cache[N_LAYER] = {0};
        Value *loss = value_new(0.0);
        for (size_t pos_id = 0; pos_id < n; pos_id++) {
            uint8_t token_id = tokens[pos_id];
            uint8_t target_id = tokens[pos_id + 1];
            Vector *logits = gpt(&params->state_dict, token_id, pos_id, cache);
            Vector *probs = softmax(logits);
            // printf("logits[%lu]=%lf\n", idx, logits->array[idx]->data);
            // printf("probs[%lu]=%lf\n", target_id, probs->array[target_id]->data);
            // printf("probs->len %lu, target_id: %u\n", probs->len, target_id);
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
        printf("step %4ld / %4d | loss %4f\n", step+1, NUM_STEPS, loss->data);
        cache_clear(cache);
        free(tokens);
    }
    free(m);
    free(v);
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

void inference(Parameters *params, Tokenizer *tokenizer)
{
    Value *v_temp = value_new(TEMPERATURE);
    printf("\n--- inference (new, hallucinated names) ---\n");
    for (size_t sample_idx = 0; sample_idx < 20; sample_idx++) {
        Cache cache[N_LAYER] = {0};
        uint8_t token_id = tokenizer->BOS;
        char sample[BLOCK_SIZE+1] = {0};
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

            // printf("token[%d]: %c", token_id, tokenizer->array[token_id]);
            if (token_id == tokenizer->BOS) {
                break;
            }
            sample[pos_id] = tokenizer->array[token_id];
        }
        printf("sample %2ld: %s\n", sample_idx+1, sample);
        cache_clear(cache);
    }
}

int main(void)
{
    random_init();

    // Tokenize
    char **docs = calloc(FILE_LINE_COUNT, sizeof(char*));
    size_t count = readdocs(docs);
    shuffle(count, docs);

    Tokenizer tokenizer;
    tokenize_init(&tokenizer, count, docs);

    // Init parameters
    Parameters params;
    params_init(&params, tokenizer.vocab_size);

    // GPT
    train(&params, &tokenizer, count, docs);
    inference(&params, &tokenizer);

    params_free(&params);
    tokenizer_clear(&tokenizer);
    free_docs(count, docs);
    free(docs);
    return 0;
}
