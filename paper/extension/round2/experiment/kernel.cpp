// Fresh certificates use the original grid, fixed nominal rollout, and the same terminal switch.
// The ABI returns true for a complete feasible witness and the observed first action.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" {
struct Plant {
    double dt, g, umax, theta_max, omega_max, ftol;
    double m00, m01, m11, clip_switch, kf0, kf1, kp0, kp1;
};
}

struct Test {
    const Plant &p;
    const double *offset, *pair, *clip;
    int n;
    bool vertex;
    double rterminal;

    double mnorm2(double th, double om) const {
        return p.m00*th*th + 2*p.m01*th*om + p.m11*om*om;
    }

    bool pass(double th, double om, double first, double *plan) const {
        double u=first;
        for(int j=0; j<n; ++j) {
            if (std::abs(u)>p.umax-offset[4*j+2]+p.ftol) return false;
            if (plan) {plan[3*j]=th; plan[3*j+1]=om; plan[3*j+2]=u;}
            const double next_th=th+p.dt*om;
            om+=p.dt*(p.g*std::sin(th)+u);
            th=next_th;
            const int k=j+1;
            const double *row=offset+4*k;
            if (std::abs(th)>p.theta_max-row[0]+p.ftol ||
                std::abs(om)>p.omega_max-row[1]+p.ftol) return false;
            const double energy=4*th*th+0.25*om*om;
            if(vertex) {
                for(int h=0; h<3; ++h) {
                    const double *coef=pair+9*k+3*h;
                    const double extra=coef[2]+std::abs(coef[0]*th+coef[1]*om);
                    if(energy+extra>1+p.ftol) return false;
                }
            } else if(energy>1-row[3]+p.ftol) return false;
            const double norm=mnorm2(th,om);
            if(k==n) {
                if(plan) {plan[3*k]=th; plan[3*k+1]=om;}
                return norm <= (rterminal+p.ftol)*(rterminal+p.ftol);
            }
            const double raw=norm<=p.clip_switch*p.clip_switch
                ? p.kf0*th+p.kf1*om : p.kp0*th+p.kp1*om;
            u=std::clamp(raw, -clip[k], clip[k]);
        }
        return false;
    }
    bool start(double th, double om) const {
        return 4*th*th+0.25*om*om<=1+p.ftol &&
            std::abs(th)<=p.theta_max+p.ftol && std::abs(om)<=p.omega_max+p.ftol;
    }
};
extern "C" {
void grid_masks(const Plant *plant, const double *offset, const double *pair,
                const double *clip, int horizon, int vertex, double radius,
                const double *grid, int ng, const double *states, int nx, uint8_t *mask) {
    Test test{*plant,offset,pair,clip,horizon,vertex!=0,radius};
    for(int i=0;i<nx;++i) {
        const double th=states[2*i], om=states[2*i+1];
        if(!test.start(th,om)) continue;
        for(int j=0;j<ng;++j)
            if(test.pass(th,om,grid[j],nullptr)) mask[i*((ng+7)/8)+j/8] |= (1u<<(j%8));
    }
}
int solve(const Plant *plant, const double *offset, const double *pair, const double *clip,
          int horizon, int vertex, double radius, const double *grid, int ng,
          double th, double om, double desired, double *plan, int *evaluated) {
    Test test{*plant,offset,pair,clip,horizon,vertex!=0,radius};
    *evaluated=0;
    if(!test.start(th,om)) return -1;
    // Same global argmin as exhaustive ascending-grid enumeration; the lower index breaks ties.
    int hi=int(std::lower_bound(grid,grid+ng,desired)-grid), lo=hi-1;
    while(lo>=0 || hi<ng) {
        const bool take_low=lo>=0 && (hi==ng || desired-grid[lo]<=grid[hi]-desired);
        const int index=take_low ? lo-- : hi++;
        ++*evaluated;
        if(test.pass(th,om,grid[index],plan)) return index;
    }
    return -1;
}
}
