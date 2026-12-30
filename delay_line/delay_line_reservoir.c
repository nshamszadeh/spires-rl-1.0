#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <cblas.h>
#include <lapacke.h>

#include "delay_line_reservoir.h"

struct delay_line_reservoir {
    spires_reservoir *phys_node;
    size_t N;
    size_t num_inputs;
    size_t num_outputs;
    double theta;
    double feedback_gain;
    double input_gain;
    double dt;
    int micro_steps_per_node;

    spires_neuron_type neuron_type;
    double *neuron_params;

    double *mask;           /* [N x num_inputs] */
    double *delay_buffer;   /* [N] */
    double *node_states;    /* [N] */
    double *W_out;          /* [num_outputs x N] */

    size_t *spike_counts;   /* per-node spike count for current step */
    size_t total_spikes;    /* total spikes across all steps */
    size_t total_steps;     /* number of delay_line_step calls */
    size_t prev_step_spikes;
    size_t curr_step_spikes;
    double branching_sum;
    size_t branching_count;
};

static double urand01(void) { return (double)rand() / (double)RAND_MAX; }

delay_line_reservoir *delay_line_create(const delay_line_config *cfg)
{
    if (!cfg) return NULL;

    delay_line_reservoir *dl = calloc(1, sizeof(*dl));
    if (!dl) return NULL;

    dl->N            = cfg->num_virtual_nodes;
    dl->num_inputs   = cfg->num_inputs;
    dl->num_outputs  = cfg->num_outputs;
    dl->theta        = cfg->theta;
    dl->feedback_gain = cfg->feedback_gain;
    dl->input_gain   = cfg->input_gain;
    dl->dt           = cfg->dt;
    dl->neuron_type  = cfg->neuron_type;
    dl->neuron_params = cfg->neuron_params;

    dl->micro_steps_per_node = (int)llround(cfg->theta / cfg->dt);
    if (dl->micro_steps_per_node < 1) dl->micro_steps_per_node = 1;

    spires_reservoir_config rcfg = {
        .num_neurons     = 1,
        .num_inputs      = 1,
        .num_outputs     = 1,
        .spectral_radius = 0.0,
        .ei_ratio        = 0.5,
        .input_strength  = 1.0,
        .connectivity    = 0.0,
        .dt              = cfg->dt,
        .connectivity_type = SPIRES_CONN_RANDOM,
        .neuron_type     = cfg->neuron_type,
        .neuron_params   = cfg->neuron_params,
    };

    if (spires_reservoir_create(&rcfg, &dl->phys_node) != SPIRES_OK) {
        free(dl);
        return NULL;
    }

    dl->mask         = malloc(dl->N * dl->num_inputs * sizeof(double));
    dl->delay_buffer = calloc(dl->N, sizeof(double));
    dl->node_states  = calloc(dl->N, sizeof(double));
    dl->W_out        = calloc(dl->num_outputs * dl->N, sizeof(double));
    dl->spike_counts = calloc(dl->N, sizeof(size_t));
    dl->total_spikes = 0;
    dl->total_steps  = 0;
    dl->prev_step_spikes = 0;
    dl->curr_step_spikes = 0;
    dl->branching_sum   = 0.0;
    dl->branching_count = 0;

    if (!dl->mask || !dl->delay_buffer || !dl->node_states || !dl->W_out || !dl->spike_counts) {
        delay_line_destroy(dl);
        return NULL;
    }

    for (size_t i = 0; i < dl->N * dl->num_inputs; i++)
        dl->mask[i] = (urand01() < 0.5) ? 1.0 : -1.0;

    return dl;
}

void delay_line_destroy(delay_line_reservoir *dl)
{
    if (!dl) return;
    if (dl->phys_node) spires_reservoir_destroy(dl->phys_node);
    free(dl->mask);
    free(dl->delay_buffer);
    free(dl->node_states);
    free(dl->W_out);
    free(dl->spike_counts);
    free(dl);
}

void delay_line_reset(delay_line_reservoir *dl)
{
    if (!dl) return;
    spires_reservoir_reset(dl->phys_node);
    memset(dl->delay_buffer, 0, dl->N * sizeof(double));
    memset(dl->node_states, 0, dl->N * sizeof(double));
    memset(dl->spike_counts, 0, dl->N * sizeof(size_t));
    dl->total_spikes = 0;
    dl->total_steps  = 0;
    dl->prev_step_spikes = 0;
    dl->curr_step_spikes = 0;
    dl->branching_sum   = 0.0;
    dl->branching_count = 0;
}

void delay_line_step(delay_line_reservoir *dl, const double *input)
{
    if (!dl || !input) return;

    size_t N = dl->N;
    size_t Q = dl->num_inputs;
    double V_reset = dl->neuron_params[1];

    dl->prev_step_spikes = dl->curr_step_spikes;
    dl->curr_step_spikes = 0;

    for (size_t i = 0; i < N; i++) {
        double j = 0.0;
        for (size_t q = 0; q < Q; q++)
            j += dl->mask[i * Q + q] * input[q];

        double total_input = dl->input_gain * j
                           + dl->feedback_gain * dl->delay_buffer[i];

        double v_before;
        spires_read_reservoir_state(dl->phys_node, &v_before);

        for (int m = 0; m < dl->micro_steps_per_node; m++)
            spires_step(dl->phys_node, &total_input);

        double v;
        spires_read_reservoir_state(dl->phys_node, &v);
        dl->node_states[i] = v;

        if (fabs(v - V_reset) < 1e-12 && fabs(v_before - V_reset) > 1e-12) {
            dl->spike_counts[i]++;
            dl->curr_step_spikes++;
        }
    }

    dl->total_spikes += dl->curr_step_spikes;
    dl->total_steps++;

    if (dl->prev_step_spikes > 0) {
        dl->branching_sum += (double)dl->curr_step_spikes / (double)dl->prev_step_spikes;
        dl->branching_count++;
    }

    memcpy(dl->delay_buffer, dl->node_states, N * sizeof(double));
}

void delay_line_compute_output(const delay_line_reservoir *dl, double *output)
{
    if (!dl || !output) return;
    size_t N = dl->N;
    size_t D = dl->num_outputs;

    for (size_t d = 0; d < D; d++) {
        double sum = 0.0;
        for (size_t i = 0; i < N; i++)
            sum += dl->W_out[d * N + i] * dl->node_states[i];
        output[d] = sum;
    }
}

void delay_line_read_states(const delay_line_reservoir *dl, double *buffer)
{
    if (!dl || !buffer) return;
    memcpy(buffer, dl->node_states, dl->N * sizeof(double));
}

size_t delay_line_num_nodes(const delay_line_reservoir *dl)
{
    return dl ? dl->N : 0;
}

static int solve_system(double *A, double *b, double *x, int n)
{
    int *ipiv = malloc(n * sizeof(int));
    double *A_cp = malloc((size_t)n * n * sizeof(double));
    double *b_cp = malloc(n * sizeof(double));
    if (!ipiv || !A_cp || !b_cp) { free(ipiv); free(A_cp); free(b_cp); return -1; }

    memcpy(A_cp, A, (size_t)n * n * sizeof(double));
    memcpy(b_cp, b, n * sizeof(double));

    int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, n, 1, A_cp, n, ipiv, b_cp, 1);

    if (info == 0)
        memcpy(x, b_cp, n * sizeof(double));
    else
        fprintf(stderr, "LAPACKE_dgesv failed (info=%d)\n", info);

    free(ipiv); free(A_cp); free(b_cp);
    return info;
}

void delay_line_train_ridge(delay_line_reservoir *dl,
                            const double *input_series,
                            const double *target_series,
                            size_t total_length,
                            size_t washout,
                            double lambda)
{
    if (!dl || !input_series || !target_series) return;
    if (washout >= total_length) return;

    size_t N = dl->N;
    size_t Q = dl->num_inputs;
    size_t D = dl->num_outputs;
    size_t train_len = total_length - washout;

    double *X = malloc(train_len * N * sizeof(double));
    if (!X) return;

    delay_line_reset(dl);

    for (size_t t = 0; t < washout; t++)
        delay_line_step(dl, &input_series[t * Q]);

    for (size_t t = 0; t < train_len; t++) {
        delay_line_step(dl, &input_series[(washout + t) * Q]);
        memcpy(&X[t * N], dl->node_states, N * sizeof(double));
    }

    double *A = calloc(N * N, sizeof(double));
    if (!A) { free(X); return; }

    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                (int)N, (int)N, (int)train_len,
                1.0, X, (int)N, X, (int)N,
                0.0, A, (int)N);

    for (size_t i = 0; i < N; i++)
        A[i * N + i] += lambda;

    double *b = malloc(N * sizeof(double));
    double *Y_d = malloc(train_len * sizeof(double));
    if (!b || !Y_d) { free(X); free(A); free(b); free(Y_d); return; }

    for (size_t d = 0; d < D; d++) {
        for (size_t t = 0; t < train_len; t++)
            Y_d[t] = target_series[t * D + d];

        cblas_dgemv(CblasRowMajor, CblasTrans,
                    (int)train_len, (int)N, 1.0, X, (int)N,
                    Y_d, 1, 0.0, b, 1);

        solve_system(A, b, &dl->W_out[d * N], (int)N);
    }

    free(X); free(A); free(b); free(Y_d);
}

double *delay_line_run(delay_line_reservoir *dl,
                       const double *input_series, size_t series_length)
{
    if (!dl || !input_series) return NULL;

    size_t Q = dl->num_inputs;
    size_t D = dl->num_outputs;

    double *outputs = malloc(series_length * D * sizeof(double));
    if (!outputs) return NULL;

    for (size_t t = 0; t < series_length; t++) {
        delay_line_step(dl, &input_series[t * Q]);
        delay_line_compute_output(dl, &outputs[t * D]);
    }

    return outputs;
}

void delay_line_spike_stats(const delay_line_reservoir *dl,
                            double *spike_rate, double *branching_ratio)
{
    if (!dl) return;
    if (spike_rate) {
        if (dl->total_steps > 0)
            *spike_rate = (double)dl->total_spikes / (double)(dl->total_steps * dl->N);
        else
            *spike_rate = 0.0;
    }
    if (branching_ratio) {
        if (dl->branching_count > 0)
            *branching_ratio = dl->branching_sum / (double)dl->branching_count;
        else
            *branching_ratio = 0.0;
    }
}
