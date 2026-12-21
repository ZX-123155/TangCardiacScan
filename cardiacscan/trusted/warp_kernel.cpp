// 只加速 Renal3D89 的三线性反解与六面体积分点行列式，不改变力学或控制律。
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
struct Axis {
    const double *p;
    int n;
    int locate(double v, double &a) const {
        int i = int(std::upper_bound(p,p+n,v)-p)-1;
        i = std::clamp(i,0,n-2);
        a = std::clamp((v-p[i])/(p[i+1]-p[i]),0.,1.);
        return i;
    }
    bool contains(double v) const { return v>=p[0] && v<=p[n-1]; }
};

struct Field {
    Axis x,y,z;
    double base;
    const double *top,*u;
    bool sample(const double* q, double* value) const {
        double a,b,c;
        int i=x.locate(q[0],a), j=y.locate(q[1],b);
        int id=i*y.n+j;
        const double roof=(1-a)*((1-b)*top[id]+b*top[id+1])
                          +a*((1-b)*top[id+y.n]+b*top[id+y.n+1]);
        double h=(q[2]-base)/(roof-base);
        int k=z.locate(h,c);
        std::fill(value,value+3,0.);
        for(int dx=0;dx<2;++dx)
            for(int dy=0;dy<2;++dy) {
                const double w=(dx?a:1-a)*(dy?b:1-b);
                const double* p=u+3*((id+dx*y.n+dy)*z.n+k);
                for(int d=0;d<3;++d) value[d]+=w*((1-c)*p[d]+c*p[d+3]);
            }
        return h>=0 && h<=1.004 && x.contains(q[0]) && y.contains(q[1]);
    }
};
}

extern "C" double inverse_grid(int nx,int ny,int nz,const double* axes,double base,
                               const double* top,const double* u,int n,const double* target,
                               int iterations,double* q,uint8_t* valid) {
    const Field field{{axes,nx},{axes+nx,ny},{axes+nx+ny,nz},base,top,u};
    for(int step=0;step<iterations;++step) {
        double largest=0;
        for(int i=0;i<3*n;i+=3) {
            double du[3];
            field.sample(q+i,du);
            for(int d=0;d<3;++d) {
                double diff=target[i+d]-(q[i+d]+du[d]);
                largest=std::max(largest,std::abs(diff));
                q[i+d]+=diff;
            }
        }
        if(largest<2e-6) break;
    }
    double maximum=0;
    for(int i=0;i<3*n;i+=3) {
        double du[3],squared=0.;
        valid[i/3]=field.sample(q+i,du);
        if(!valid[i/3]) continue;
        for(int d=0;d<3;++d) {
            double diff=q[i+d]+du[d]-target[i+d];
            squared+=diff*diff;
        }
        maximum=std::max(maximum,squared);
    }
    return 1000*std::sqrt(maximum);
}

extern "C" void hex_determinants(int elements,int count,const double* vertices,const int64_t* cells,
                                 const double* gradients,double* result) {
    for(int i=0;i<elements;++i)
        for(int g=0;g<count;++g) {
            double j[9]={};
            for(int node=0;node<8;++node) {
                const double *v=vertices+3*cells[8*i+node];
                const double *d=gradients+3*(8*g+node);
                for(int r=0;r<3;++r)
                    for(int c=0;c<3;++c) j[3*r+c]+=v[r]*d[c];
            }
            result[g*elements+i]=j[0]*(j[4]*j[8]-j[5]*j[7])
                                -j[1]*(j[3]*j[8]-j[5]*j[6])
                                +j[2]*(j[3]*j[7]-j[4]*j[6]);
        }
}
