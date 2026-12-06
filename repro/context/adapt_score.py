"""Balanced production-Player evaluation of Walker body-policy state dictionaries."""
from collections import Counter
import math

from body_study import COLS, KEYS
from experiment import OUTCOMES, ROUTE, RouteReader, fresh_directory, require, save_csv, strict_load, torch_setup
from factorial_study import physics


def evaluate_body_cells(p, m, seed, method, out, port, state, *, configure_actor=None):
    """Build the optional actor readout before strict loading; always score real, unchanged physics."""
    import numpy as np
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
    from body_policy import make_body_policy
    eval_seed=seed+p['eval_seed_offset']; torch=torch_setup('cpu',eval_seed)
    policy=make_body_policy(method,seed=eval_seed)
    if configure_actor is not None:
        configure_actor(policy.actor)
    strict_load(policy.actor,state); policy.actor.eval().requires_grad_(False)
    summaries=[]; agents, quota=p['agents'],p['episodes_per_agent']
    for cell in m['cells']:
        d=fresh_directory(out/cell['cell']); route=d/'route-all.csv'; reader=RouteReader(route)
        par,engine,stats=EnvironmentParametersChannel(),EngineConfigurationChannel(),StatsSideChannel()
        vals=dict(**ROUTE,terrain_randomize=0.,context_mode=1.,slope_degrees=cell['slope'],friction_scale=cell['friction'],terrain_seed=eval_seed,walker_dynamics_seed=eval_seed)
        vals.update(zip(KEYS,cell['body']))
        for k,v in vals.items(): par.set_float_parameter(k,float(v))
        engine.set_configuration_parameters(width=84,height=84,quality_level=5,time_scale=p['time_scale'],target_frame_rate=-1,capture_frame_rate=60)
        env=UnityEnvironment(file_name=m['env'],base_port=port,seed=eval_seed,no_graphics=True,timeout_wait=120,
                             side_channels=[par,engine,stats],log_folder=str(d),additional_args=['-batchmode','-nographics','--route-csv',str(route)])
        count=Counter(); selected=[]; processed=0
        want=[math.log(cell['friction']),cell['slope']/15,cell['body'][0]-1,*[(x-1)/.25 for x in cell['body'][1:]]]
        try:
            env.reset(); behavior,=env.behavior_specs
            require(env.behavior_specs[behavior].observation_specs[0].shape==(250,), 'Wrong body Player')
            torch.manual_seed(eval_seed)
            for _ in range(20000):
                dec,_=env.get_steps(behavior)
                if len(dec):
                    require(np.isfinite(dec.obs[0]).all() and np.allclose(dec.obs[0][:,243:],want,atol=1e-5),'Incorrect reported body context')
                    with torch.inference_mode(): env.set_actions(behavior,policy.get_action(dec).env_action)
                env.step(); stats.get_and_reset_stats(); reader.update()
                for row in reader.rows[processed:]:
                    if row['outcome']=='interrupted': continue
                    physics(row,cell['slope'],cell['friction'],1)
                    require(all(abs(float(row[k])-v)<1e-4 for k,v in zip(COLS,cell['body'])) and abs(float(row['total_mass'])-109)<.002,'Incorrect physical body evaluation')
                    a=int(row['agent']); require(0<=a<agents, 'Unexpected route agent ID')
                    if count[a]<quota: count[a]+=1; selected.append(row)
                processed=len(reader.rows)
                if len(selected)==agents*quota: break
            require(len(count)==agents and all(x==quota for x in count.values()),'Incomplete balanced evaluation')
        finally: env.close()
        save_csv(d/'episodes.csv',selected); outcomes=Counter(r['outcome'] for r in selected)
        summaries.append({k:v for k,v in cell.items() if k!='body'} | dict(method=method,seed=seed,episodes=len(selected),**{k:outcomes[k] for k in OUTCOMES}))
    require(all(v.equal(state[k]) for k,v in policy.actor.state_dict().items()), 'Eval changed actor state')
    save_csv(out/'cells.csv',summaries)
