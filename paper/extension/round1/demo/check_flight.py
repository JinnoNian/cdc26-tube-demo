"""Independent stored-log checks and an equal-objective backup-tail witness."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

from audit_demo import HERE, flight, rigid, read_frozen, write_json


def main(out):
    comparisons = []
    for model in ("outer", "rigid_guarded", "rigid_unguarded"):
        for n in (9, 12):
            first = flight.FIRST_SEED if model == "outer" else rigid.HELD_OUT_SEED
            count = 24 if model == "outer" else 8
            with np.load(out / f"{model}_N{n}_rl.npz") as base:
                for method in flight.METHODS:
                    with np.load(out / f"{model}_N{n}_{method}.npz") as run:
                        assert np.array_equal(base["states"][:,0],run["states"][:,0])
                        assert np.array_equal(base["gusts"],run["gusts"])
                        assert np.array_equal(np.arange(first,first+count),run["seed"])
                        max_gust=float(np.linalg.norm(run["gusts"],axis=-1).max())
                        assert max_gust <= flight.WIND + 1e-14
                        max_action=float(np.abs(run["actions"]).max())
                        assert max_action <= flight.INPUT + 1e-6
                        A=np.kron(flight.A,np.eye(3))
                        B=np.kron(flight.B[:,None],np.eye(3))
                        delta=run["states"][:,1:] -run["states"][:,:-1]@A.T-run["actions"]@B.T
                        model_gap = float(np.abs(delta-run["gusts"]@B.T).max())
                        if model == "outer":
                            assert model_gap<=1e-12
                        req=[]
                        for k in range(flight.STEPS):
                            p,v,a=flight.reference(k)
                            req.append(flight.policy_action(run["states"][:,k], p, goal_velocity=v, feedforward=a))
                        np.testing.assert_allclose(np.swapaxes(req,0,1),run["requests"],rtol=0,atol=1e-14)
                        comparisons.append({"model":model,"horizon":n,"method":method,"seeds":count,
                                            "pairwise_inputs_identical":True,"frozen_policy_actions_verified":True,
                                            "max_abs_step_error_minus_logged_wind":model_gap,
                                            "max_wind_norm":max_gust,"max_abs_action_component":max_action})
    n=12
    qp=flight.Planner("contraction",n)
    x=np.array([0.,0.,2.4,0.,0.,0.])
    lo,hi=qp.bounds(x)
    candidate=np.zeros((3,n))
    # Both action sequences apply a zero first input. These two subsequent
    # kicks cancel at terminal velocity. The hover anchor is free in position.
    candidate[0,1]=.1; candidate[0,2]=-flight.DECAY*.1
    def max_excess(u):
        y=u@qp.G.T
        return float(max(np.max(lo-y),np.max(y-hi)))
    witness={"state":x.tolist(),"request":[0.,0.,0.],
             "first_action_both":[0.,0.,0.],"zero_tail_objective":0.,"second_tail_objective":0.,
             "zero_sequence_max_constraint_excess":max_excess(np.zeros_like(candidate)),
             "alternative_max_constraint_excess":max_excess(candidate),"alternative_controls":candidate.tolist()}
    assert witness["alternative_max_constraint_excess"]<1e-13 and witness["zero_sequence_max_constraint_excess"]<1e-13
    # Re-evaluate the reported static 144-query sweep separately from the flights.
    frozen=read_frozen("flights.js")["sweep"]
    actual=flight.pack(flight.horizon_sweep())
    write_json(out / "query_sweep.json", {"recomputed":actual,"archived":frozen,"identical":actual==frozen})
    frozen_rigid=read_frozen("rigidbody.js")
    open_loop_replay=[]
    for name,block in (("guarded_9",frozen_rigid),("guarded_12",frozen_rigid["longHorizon"]),
                       ("unguarded_9",frozen_rigid["matchedUnguarded"]),("unguarded_12",frozen_rigid["matchedUnguardedLong"])):
        for method,rec in block["flights"].items():
            sim=rigid.Quadrotor()
            states=[np.array(rec["initialState"])]
            for u,w in zip(rec["actions"],rec["gusts"]):
                states.append(sim(states[-1],np.asarray(u),np.asarray(w),flight.DT))
            max_abs=float(np.abs(np.asarray(states)-np.asarray(rec["states"])).max())
            assert max_abs<1e-6, (name,method,max_abs)
            open_loop_replay.append({"config":name,"method":method,"seed":rec["seed"],"max_abs_state_gap":max_abs})
    write_json(out / "independent_checks.json", {"log_checks":comparisons,"equal_objective_witness":witness,
                                               "archived_command_rigid_replay":open_loop_replay})
    print(len(comparisons),"paired blocks validated; archived query sweep equal:",actual==frozen)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"verified")
    args=parser.parse_args();main(args.out)
