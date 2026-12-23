// Keep the archived servo and integration exactly as implemented.
#define run cross_step
#include "../cross_frequency_response/step.cpp"
#undef run

extern "C" int run(const mjModel* m, mjData* d, int first, int count, double w,
                   const double* ctrl, const int* index, double* out) {
  const int p=index[4];
  for (int n=0; n<count; ++n, out+=28) {
    int stop=cross_step(m,d,first+n,1,w,ctrl,index,out);
    if(stop) return stop;
    // Second paddle, order as for the first except the redundant spring column.
    int adr=m->dof_Madr[p];
    out[22]=d->qfrc_fluid[p];
    out[23]=d->qfrc_bias[p];
    out[24]=out[27]=0;
    out[25]=d->qM[adr]*d->qacc[p];
    out[26]=d->qfrc_constraint[p];
    for(int j=m->dof_parentid[p]; j>=0; j=m->dof_parentid[j]) {
      double term=d->qM[++adr]*d->qacc[j];
      if(j==index[6]) out[24]=term;
      else out[27]+=term;
    }
  }
  return 0;
}
