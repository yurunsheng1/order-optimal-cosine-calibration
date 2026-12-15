// Independent principal blocks of Li's CYCLIC. C-contiguous matrix, int32 permutation.
// Build on Apple Silicon: clang++ -O3 -std=c++17 -dynamiclib -framework Accelerate li_blocks.cpp -o /tmp/li_blocks.dylib
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <atomic>
using std::vector;
struct Task {
    float *matrix;
    int n,b,limit;
    const int *idx;
    float *errors;
    int *iters;
};

static double dot(const vector<double>& a,const vector<double>& b){
    double t=0;
    for(size_t i=0;i<a.size();++i) t+=a[i]*b[i];
    return t;
}

static void solve(void *context, size_t group){
    Task &p=*(Task*)context;
    int b=p.b, n=p.n;
    const int *id=p.idx+group*b;
    vector<float> a(b*b),v(b*b),d(b),h(b*b);
    int lw=2*b*b+10*b+128, liw=6*b+16, info=0;
    vector<float> work(lw);
    vector<int> iw(liw);
    vector<double> y(b),g(b),old(b),step(b),diff(b),tmp(b),inv(b*b);
    for(int j=0;j<b;++j){
        for(int i=0;i<b;++i) a[j*b+i]=p.matrix[id[j]*n+id[i]];
        a[j*b+j]=1;
    }
    // Dual objective: .5 ||(A+diag y)_+||_F^2 - sum y.
    // The diagonal residual is its gradient. Use inverse BFGS with backtracking.
    double last=0,err=0;
    int it=0;
    for(;;){
        v=a;
        double obj=0;
        for(int i=0;i<b;++i){v[i*b+i]+=y[i];obj-=y[i];}
        char job='V',uplo='L';
        ssyevd_(&job,&uplo,&b,v.data(),&b,d.data(),work.data(),&lw,iw.data(),&liw,&info);
        if(info){p.errors[group]=-1;return;}
        ++it;
        int start=0;
        while(start<b && d[start]<=0) ++start;
        if(start==b){p.errors[group]=-1;return;}
        std::fill(g.begin(),g.end(),-1.);
        for(int j=start;j<b;++j){
            obj+=.5*double(d[j])*d[j];
            float *col=v.data()+b*j;
            for(int i=0;i<b;++i) g[i]+=double(col[i])*col[i]*d[j];
        }
        err=0;
        for(auto z:g)err=std::max(err,std::abs(z));
        if(err<1e-5 || it>=p.limit){
            auto z=v.data()+b*start;
            for(int j=start;j<b;++j){
                float s=std::sqrt(d[j]);
                for(int i=0;i<b;++i)v[j*b+i]*=s;
            }
            cblas_sgemm(CblasColMajor,CblasNoTrans,CblasTrans,b,b,b-start,1,z,b,z,b,0,h.data(),b);
            for(int i=0;i<b;++i)g[i]=1./std::sqrt(1.+g[i]);
            for(int i=0;i<b;++i){
                for(int j=0;j<i;++j){
                    float r=std::clamp(float(g[i]*h[i*b+j]*g[j]),-1.f,1.f);
                    p.matrix[id[i]*n+id[j]]=p.matrix[id[j]*n+id[i]]=r;
                }
            }
            p.errors[group]=err;p.iters[group]=it;
            return;
        }
        if(it>1 && obj>last+1e-5*std::max(1.,std::abs(last))){
            for(int i=0;i<b;++i){step[i]*=.5;y[i]-=step[i];}
            continue;
        }
        if(it>1){
            for(int i=0;i<b;++i)diff[i]=g[i]-old[i];
            double curv=dot(diff,step);
            if(curv>1e-15){
                if(it==2){
                    double scale=curv/dot(diff,diff);
                    for(int i=0;i<b;++i)inv[i*b+i]=scale;
                }
                cblas_dgemv(CblasRowMajor,CblasNoTrans,b,b,1,inv.data(),b,diff.data(),1,0,tmp.data(),1);
                double theta=(1+dot(tmp,diff)/curv)/curv;
                for(int i=0;i<b;++i){
                    double c1=theta*step[i]-tmp[i]/curv,c2=-step[i]/curv;
                    for(int j=0;j<b;++j)inv[i*b+j]+=c1*step[j]+c2*tmp[j];
                }
            }
        }else for(int i=0;i<b;++i)inv[i*b+i]=1.;
        cblas_dgemv(CblasRowMajor,CblasNoTrans,b,b,-1,inv.data(),b,g.data(),1,0,step.data(),1);
        for(int i=0;i<b;++i)y[i]+=step[i];
        last=obj;old=g;
    }
}

extern "C" void cycle(float *matrix, int n, int b, int limit, const int *idx, float *errors, int *iters){
    Task task{matrix,n,b,limit,idx,errors,iters};
    dispatch_apply_f(n/b,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&task,solve);
}
