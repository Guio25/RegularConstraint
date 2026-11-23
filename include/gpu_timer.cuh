#ifndef GPU_TIMER_CUH
#define GPU_TIMER_CUH

double gpu_timer_begin(void);
void gpu_timer_accumulate(double *t0);

void gpu_timer_start(void);
double gpu_timer_end(void);

#endif