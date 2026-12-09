"""Directional mismatch audit for archived applied accelerations in the flight simulation."""
import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
HANDOFF = HERE.parents[1]
PROJECT = HANDOFF.parent
DEMO = Path(os.environ.get("CDC2026_DEMO_SOURCE", PROJECT / "cdc26-tube-demo"))
sys.path.insert(0, str(DEMO / "scripts"))
import flight_experiment as fx
import rigidbody_validation as rb

TOL = 1e-7
CASES = ("rigid_guarded", "rigid_unguarded")
METHODS = tuple(fx.METHODS)
SOURCE = ("orientation", "allocation", "rotor_response", "translation", "wind")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=rows[0].keys())
        output.writeheader()
        output.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def substep_model(dt, substep):
    # With constant sampled specific force f and linear drag, the actual
    # simulator midpoint translation is an affine discrete map at each substep.
    m = int(np.ceil(dt / substep))
    h = dt/m
    drag = rb.DRAG_RATE
    beta = h*(1-drag*h/2)
    trans = np.array([[1., beta], [0., 1-drag*beta]])
    inp = np.array([h*h/2, beta])
    impulse = np.stack([np.linalg.matrix_power(trans,m-j-1) @ inp for j in range(m)])
    return np.linalg.matrix_power(trans,m), impulse


def metrics(res):
    norm = np.sqrt(np.maximum(0., np.einsum("...ia,ij,...ja->...",res,fx.M,res)))
    # SI-coordinate Euclidean least squares matches the historical checker.
    parallel = np.einsum("i,...ia->...a", fx.B, res)/(fx.B@fx.B)
    off = res - fx.B[:, None]*parallel[..., None, :]
    transverse = res[...,0,:]-fx.B[0]/fx.B[1]*res[...,1,:]
    return norm,np.linalg.norm(parallel,axis=-1),np.linalg.norm(off,axis=(-1,-2)),np.linalg.norm(transverse,axis=-1)


def residual(states, actions):
    x = states.reshape(*states.shape[:-1], 2, 3)
    return x[:,1:] - np.einsum("ij,ntja->ntia",fx.A,x[:,:-1]) - fx.B[:,None] * actions[:,:,None,:]


class SubstepRecorder:
    """Observe original simulator locals at a fixed source line without changing the computation."""
    def __init__(self):
        self.target = rb.Quadrotor.__call__.__code__
        lines,start = inspect.getsourcelines(rb.Quadrotor.__call__)
        self.line = start + next(i for i,line in enumerate(lines)
                                 if "self.rotation = self.rotation * Rotation.from_rotvec" in line)
        self.rows = []

    def trace(self,frame,event,arg):
        if frame.f_code is self.target:
            return self.local
        return None

    def local(self,frame,event,arg):
        if event == "line" and frame.f_lineno == self.line:
            d = frame.f_locals
            n = d["orientation_mid"].apply(rb.UP)
            self.rows.append((n.copy(),d["force"].copy(),d["matrix"][:,2].copy(),
                              d["demand"].copy(),d["clipped"].copy(),
                              float(d["wrench"][0]),d["omega_mid"].copy()))
        return self.local


def decompose(batch):
    outer, impulse = substep_model(fx.DT,0.01)
    out,closure,state_errors,rotation_errors = [],[],[],[]
    for episode,seed in enumerate(batch["seed"]):
        plant = rb.Quadrotor()
        tracer = SubstepRecorder()
        start = batch["states"][episode,0].copy()
        for k,(u,gust) in enumerate(zip(batch["actions"][episode],batch["gusts"][episode])):
            tracer.rows.clear()
            try:
                sys.settrace(tracer.trace)
                end = plant(start,u,gust,fx.DT)
            finally:
                sys.settrace(None)
            normal,force,pre_normal,demand,clipped,thrust,angular = map(np.asarray,zip(*tracer.rows))
            assert len(thrust)==len(impulse)
            projected = (pre_normal*force).sum(axis=1)
            oriented = projected[:,None]*normal - force
            allocation = (clipped.sum(axis=1)-projected)[:,None]*normal
            motor = (thrust-clipped.sum(axis=1))[:,None]*normal
            source = [impulse.T @ z for z in (oriented,allocation,motor)]
            drift = ((outer-fx.A) @ start.reshape(2,3) +
                     (impulse.sum(axis=0)-fx.B)[:,None]*(u+gust))
            source.extend([drift,fx.B[:,None]*gust])
            # Record arrays in (source, P/V, axis) order.
            vals = np.stack(source)
            observed = (end.reshape(2,3)-fx.A@start.reshape(2,3)-fx.B[:,None]*u)
            error = np.max(np.abs(observed-vals.sum(axis=0)))
            pose_error = np.max(np.abs(end-batch["states"][episode,k+1]))
            attitude_error = np.max(np.abs(plant.rotation.as_matrix()-
                              Rotation.from_quat(batch["quaternions_xyzw"][episode,k+1]).as_matrix()))
            outcomes = dict(parts=vals,demands=demand,allocated=clipped,thrust=thrust,
                            thrust_normal=normal,angular_mid=angular,
                            attitude_deg=np.degrees(np.arccos(np.clip((normal*force).sum(axis=-1)/
                                            np.linalg.norm(force,axis=-1),-1,1))))
            out.append(outcomes)
            closure.append(error); state_errors.append(pose_error); rotation_errors.append(attitude_error)
            start=end
    arrays={name:np.array([row[name] for row in out]).reshape(len(batch["seed"]),len(batch["actions"][0]),*out[0][name].shape)
            for name in out[0]}
    worst={"max_abs_vector_closure":float(max(closure)),
           "max_abs_archived_state_error":float(max(state_errors)),
           "max_abs_archived_R_error":float(max(rotation_errors))}
    if max(worst.values()) > 2e-10:
        raise ValueError(worst)
    return arrays,worst


def terminal_gate():
    outer, impulse = substep_model(fx.DT,0.01)
    force = 4*rb.MAX_ROTOR_SPECIFIC_THRUST + rb.GRAVITY + fx.WIND
    V=force/rb.DRAG_RATE
    u=np.sqrt(3)*fx.INPUT
    R = abs(outer[:,1]-fx.A[:,1])*V + impulse.sum(axis=0)*force + fx.B*u
    bound = np.sqrt(R @ abs(fx.M) @ R)
    dt=fx.DT
    tau=rb.ATTITUDE_KD/rb.ATTITUDE_KP+rb.MOTOR_TIME
    margins=(fx.SPEED*tau+0.5*fx.INPUT*tau**2,fx.INPUT*tau,fx.WIND)
    guarded=fx.Planner("contraction",12,margins).terminal_radius
    # Analytic hidden-state witness: pi roll, zero angular rate, hover rotors and zero command.
    # The attitude error and all commanded moments vanish, collective demand=-g -> all clipped to zero.
    # Rotor magnitudes decay geometrically and thrust points down on every substep.
    m=len(impulse); h=dt/m
    decay=np.exp(-h/rb.MOTOR_TIME)
    mid_rotor=rb.GRAVITY*(1+decay)/2*decay**np.arange(m)
    upside_z=impulse.T@(-rb.GRAVITY-mid_rotor)
    upside_norm=float(np.sqrt(upside_z@fx.M@upside_z))
    plant=rb.Quadrotor()
    plant.rotation=Rotation.from_matrix(np.diag([1.,-1.,-1.]))
    initial=np.array([0.,0.,2.,0.,0.,0.])
    actual=plant(initial,np.zeros(3),np.zeros(3),dt)-initial
    predicted=np.zeros((2,3))
    predicted[:,2]=upside_z
    witness_error=float(np.max(np.abs(actual-predicted.flatten())))
    assert witness_error<1e-12
    return dict(dt=dt,substeps=m,translation_transition=outer.tolist(),force_cap=force,velocity_cap=V,
                residual_two_block_caps=R.tolist(),M_ball_radius=bound,RHO=fx.RHO,
                old_wind_M=fx.WM,saturated_radius=bound/(1-fx.RHO),
                finite_N12_radius=bound*(1-fx.RHO**12)/(1-fx.RHO),
                guarded_terminal_r=guarded,unguarded_terminal_r=fx.TERMINAL_RADIUS,
                guarded_max_uniform_disturbance=(1-fx.RHO)*guarded,
                unguarded_max_uniform_disturbance=(1-fx.RHO)*fx.TERMINAL_RADIUS,
                inverted_rest_witness_dz=upside_z.tolist(),
                inverted_rest_residual_M=upside_norm,witness_simulator_check=witness_error,
                inverted_witness_disturbance_minimum_saturated_radius=upside_norm/(1-fx.RHO))


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--logs",type=Path,default=HANDOFF/"round1"/"demo"/"verified")
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    verified=json.loads((args.logs/"provenance.json").read_text())
    source_hashes={}
    for file in ("scripts/flight_experiment.py","scripts/rigidbody_validation.py","model/waypoint_policy.json"):
        source_hashes[file]=digest(DEMO/file)
        if source_hashes[file]!=verified["files_sha256"][file]:
            raise ValueError(f"{file} differs from archived R1 provenance.")
    hashes={"provenance.json":digest(args.logs/"provenance.json")}
    stats=[]; parts_summary=[]; compact=[]; checks={}; matched=[]
    predictor=args.logs/"outer_N12_contraction.npz"
    hashes[predictor.name]=digest(predictor)
    with np.load(predictor) as batch:
        res=residual(batch["states"],batch["actions"])
        m,eff,off,meter=metrics(res)
        mismatch=res-fx.B[:,None]*batch["gusts"][:,:,None,:]
        assert np.max(np.abs(mismatch))<2e-12 and m.max()<=fx.WM+TOL
        checks["outer_predictor"]={"steps":int(m.size),"nonimage":int((off>TOL).sum()),
           "M_exceeds":int((m>fx.WM+TOL).sum()),"effective_wind_exceeds":int((eff>fx.WIND+TOL).sum()),
           "max_abs_wind_identity_error":float(np.max(np.abs(mismatch))),"M_peak":float(m.max())}
        np.savez_compressed(args.out/"outer_predictor.npz",M_norm=m,defect_m=meter,seed=batch["seed"])
    for case in CASES:
        episode_file=args.logs/(case+"_episodes.csv")
        hashes[episode_file.name]=digest(episode_file)
        with episode_file.open() as stream:
            episodes={ (r["method"],int(r["seed"])):r for r in csv.DictReader(stream) if r["horizon"]=="12"}
        for method in METHODS:
            path=args.logs/f"{case}_N12_{method}.npz"
            hashes[path.name]=digest(path)
            with np.load(path) as f:
                batch={key:f[key] for key in f.files}
            res=residual(batch["states"],batch["actions"])
            m,eff,off,meter=metrics(res)
            for idx,seed in enumerate(batch["seed"]):
                ref=episodes[method,int(seed)]
                exceeds=int((m[idx]>fx.WM+TOL).sum()); out_image=int(((eff[idx]>fx.WIND+TOL)|(off[idx]>TOL)).sum())
                assert (exceeds,out_image)==(int(ref["outsideMetricBoundSteps"]),int(ref["outsideWindImageSteps"]))
                compact.append(dict(case=case,method=method,seed=int(seed),M_exceeds=exceeds,
                   nonimage=int((off[idx]>TOL).sum()),over_projected_wind=int((eff[idx]>fx.WIND+TOL).sum()),
                   outside_W=out_image,max_M=float(m[idx].max()),peak_defect_m=float(meter[idx].max()),
                   geofence=int(ref["airspaceViolationEpisodes"]),min_clearance_m=float(ref["closestWallM"]),
                   substep_geofence=int(ref["outsideGeofenceSubsteps"]),
                   saturated_motor_substeps=int(ref["saturatedMotorSubsteps"]),outer_command_clips=int(ref["commandClipSteps"])))
            if method != "contraction":
                continue
            matched.append((batch["seed"],batch["states"][:,0,:],batch["goals"],batch["gusts"]))
            arrays,check=decompose(batch)
            ie,it=np.unravel_index(np.argmax(m),m.shape)
            check["M_peak_step"]={"seed":int(batch["seed"][ie]),"k":int(it),
              "residual_PV":res[ie,it].tolist(),"M_norm":float(m[ie,it]),"defect_m":float(meter[ie,it])}
            checks[case]=check
            total=arrays["parts"].sum(axis=2)
            assert np.max(np.abs(res-total))<2e-10
            # Clipping term is the difference in one-step residual if preclip commands were used in predictor.
            clip=fx.B[:,None]*(batch["actions"]-batch["unclippedActions"])[:,:,None,:]
            clipped_count=np.linalg.norm(clip,axis=(-2,-1))>1e-9
            assert np.array_equal(batch["actions"],np.clip(batch["unclippedActions"],-fx.INPUT,fx.INPUT))
            assert int(clipped_count.sum())==sum(int(episodes[method,int(s)]["commandClipSteps"]) for s in batch["seed"])
            sat=(np.max(np.abs(arrays["demands"]-arrays["allocated"]),axis=-1)>1e-10)
            assert sat.sum()==sum(int(episodes[method,int(s)]["saturatedMotorSubsteps"]) for s in batch["seed"])
            stats.append(dict(case=case,method=method,steps=m.size,
                              M_exceeds=int((m>fx.WM+TOL).sum()),M_peak=float(m.max()),
                              M_median=float(np.median(m)),off_image_steps=int((off>TOL).sum()),
                              acceleration_exceeds=int((eff>fx.WIND+TOL).sum()),
                              defect_m_min=float(meter.min()),defect_m_median=float(np.median(meter)),
                              defect_m_p95=float(np.quantile(meter,.95)),defect_m_max=float(meter.max()),
                              angular_max_radps=float(np.linalg.norm(arrays["angular_mid"],axis=-1).max()),
                              clipping_steps=int(clipped_count.sum()),saturated_substeps=int(sat.sum()),
                              total_substeps=int(sat.size),attitude_angle_p95_deg=float(np.quantile(arrays["attitude_deg"],.95))))
            for j,name in enumerate(SOURCE):
                part=arrays["parts"][:,:,j]
                _,_,_,pj=metrics(part)
                for tag,values in (("pos_m",np.linalg.norm(part[:,:,0],axis=-1)),("vel_mps",np.linalg.norm(part[:,:,1],axis=-1)),("defect_m",pj)):
                    parts_summary.append(dict(case=case,source=name,quantity=tag,median=float(np.median(values)),
                                              p95=float(np.quantile(values,.95)),maximum=float(values.max())))
            np.savez_compressed(args.out/(case+".npz"),**arrays,residual=res,
                                command_clip_predictor_difference=clip,effective_gust_norm=eff,
                                defect_m=meter,M_norm=m,seed=batch["seed"],sources=np.array(SOURCE))
    names=("flight_seed","initial_state","waypoints","gust_sequence")
    checks["rigid_pairing"]={k:bool(np.array_equal(a,b)) for k,a,b in zip(names,*matched)}
    assert all(checks["rigid_pairing"].values())
    write_csv(args.out/"per_flight.csv",compact)
    write_csv(args.out/"residual_summary.csv",stats)
    write_csv(args.out/"source_summary.csv",parts_summary)
    write_json(args.out/"checks.json",checks)
    write_json(args.out/"terminal_gate.json",terminal_gate())
    write_json(args.out/"provenance.json",{"source_sha256":source_hashes,"R1_logs_sha256":hashes,
                      "design_sha256":digest(HERE/"DESIGN.md"),"script_sha256":digest(Path(__file__)),
                      "numpy":np.__version__,"scipy":scipy.__version__,"python":platform.python_version(),
                      "tol":TOL,"rigid_seeds":list(range(8100,8108)),"outer_seeds":list(range(4200,4224))})
if __name__=="__main__":
    main()
