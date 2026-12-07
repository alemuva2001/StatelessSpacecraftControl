function run_dir=evaluate_final_neurald_on_saved_scenarios(num_episodes,prepare_only)
%EVALUATE_FINAL_NEURALD_ON_SAVED_SCENARIOS Final Simulation.m network replay.
% Reuses the 100 PD/IAC scenarios; only the final controller is simulated.
% Retains EKF feedback, conventional P/gyro, native events, dt=0.1 s,
% 120 s horizon and the shared evaluator's +/-1 mN m neural D bound.
% Saves ON/OFF activity, active-unit fractions, mean spikes and raw torques.
% Default call runs all 100. Second argument true prepares without simulating.
arguments
    num_episodes (1,1) double {mustBeInteger,mustBePositive}=100
    prepare_only (1,1) logical=false
end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Simulation'));
source=fullfile(root,'Simulation','RL_runs','20261111_022800_031');
weights=fullfile(root,'SNN','Derivative','Weights','best_model.pth');
frozen_weights=fullfile(root,'SNN','Derivative','Weights','finetune_ideal','best_model.pth');
stats=fullfile(root,'Data_D','dataset_stats.npz');
frozen_stats=fullfile(root,'SNN','Derivative','Weights','finetune_ideal','dataset_stats.npz');
assert(strcmp(digest(weights),'dd714554c3920ffdc71e03190250271f5c0a960bb27057e174cd09b11112214b'));
assert(strcmp(digest(weights),digest(frozen_weights)),'Root weights no longer match the selected final checkpoint.');
assert(strcmp(digest(stats),'8d060118f6d831f434f7b71df6b8f6b0f7619cf4b788ba8c43598f9bf4e47279'));
assert(strcmp(digest(stats),digest(frozen_stats)),'Normalization differs from the selected final checkpoint.');
history=load(fullfile(source,'summary.mat'),'history'); history=history.history;
initial=find(strcmp({history.phase},'initial_weights'));
pd=find(strcmp({history.phase},'validation_PD'));
assert(numel(initial)==100 && numel(pd)==100 && num_episodes<=100);
for n=1:numel(initial)
    seed=history(initial(n)).seed;
    partner=pd([history(pd).seed]==seed); assert(isscalar(partner));
    a=load(fullfile(source,sprintf('episode_%04d.mat',initial(n))),'p','time');
    b=load(fullfile(source,sprintf('episode_%04d.mat',partner)),'p','time');
    assert(isequaln(a.p,b.p) && isequal(a.time,b.time),'Original scenario pair does not match.');
    assert(a.p.Ideal==0 && a.p.NeuralP==0 && a.p.alpha_f==0);
    assert(numel(a.time)==1201 && abs(a.time(end)-120)<1e-9);
end
options=struct('families',{{'impulse'}},'controllers',{{'retrained_weights'}}, ...
    'replay_source',source,'checkpoint',weights,'stats_path',stats, ...
    'record_activity',true,'prepare_only',prepare_only);
fprintf('Final network: finetune_ideal (same weights/normalization as Simulation.m).\n');
fprintf('Replaying %d recorded scenarios; PD and IAC episodes will not be rerun.\n',num_episodes);
run_dir=run_neuralD_rl('compare_families',num_episodes,'','',101001,options);
end

function h=digest(path)
fid=fopen(path,'rb'); assert(fid>=0,'Cannot read %s',path);
cleanup=onCleanup(@()fclose(fid)); bytes=fread(fid,Inf,'*uint8');
hash=java.security.MessageDigest.getInstance('SHA-256'); hash.update(bytes);
h=lower(reshape(dec2hex(typecast(hash.digest(),'uint8'),2).',1,[]));
end
