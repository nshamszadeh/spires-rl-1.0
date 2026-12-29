#ifndef DELAY_LINE_RESERVOIR_H
#define DELAY_LINE_RESERVOIR_H

#include <spires.h>
#include <stddef.h>

typedef struct delay_line_reservoir delay_line_reservoir;

typedef struct {
    size_t num_virtual_nodes;   /* N */
    size_t num_inputs;          /* Q (input dimension) */
    size_t num_outputs;
    double theta;               /* virtual node separation */
    double feedback_gain;       /* loop gain — spectral radius equivalent */
    double input_gain;          /* gamma */
    double dt;
    spires_neuron_type neuron_type;
    double *neuron_params;      /* caller-owned */
} delay_line_config;

delay_line_reservoir *delay_line_create(const delay_line_config *cfg);
void   delay_line_destroy(delay_line_reservoir *dl);
void   delay_line_reset(delay_line_reservoir *dl);
void   delay_line_step(delay_line_reservoir *dl, const double *input);
void   delay_line_compute_output(const delay_line_reservoir *dl, double *output);
void   delay_line_read_states(const delay_line_reservoir *dl, double *buffer);
size_t delay_line_num_nodes(const delay_line_reservoir *dl);

void delay_line_train_ridge(delay_line_reservoir *dl,
                            const double *input_series,
                            const double *target_series,
                            size_t total_length,
                            size_t washout,
                            double lambda);

double *delay_line_run(delay_line_reservoir *dl,
                       const double *input_series, size_t series_length);

void delay_line_spike_stats(const delay_line_reservoir *dl,
                            double *spike_rate, double *branching_ratio);

#endif
