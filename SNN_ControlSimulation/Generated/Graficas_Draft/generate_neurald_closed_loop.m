function run_dir=generate_neurald_closed_loop(num_pairs,first_seed,prepare_only)
%GENERATE_NEURALD_CLOSED_LOOP Paired PD/original-IAC impulse evaluation.
% Defaults: 100 independent scenarios, 200 closed-loop simulations.
% Same initial conditions, stars and disturbances within each pair.
% Ideal=0, conventional P, gyro feedforward, no neural D output filter.
% Does not train or overwrite weights, source model or earlier runs.
% Third argument true validates preparation without starting simulations.
arguments
    num_pairs (1,1) double {mustBeInteger,mustBePositive}=100
    first_seed (1,1) double {mustBeInteger,mustBeNonnegative}=101001
    prepare_only (1,1) logical=false
end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Simulation'));
weights=fullfile(root,'SNN','Derivative','Weights','IAC','best_model.pth');
assert(strcmp(file_hash(weights),'1d520d90a46b6e0675ebbb2813efcb93aea113b75de6e20bdf60ab0cd052af52'), ...
    'The checkpoint differs from the original IAC network.');
stats=fullfile(root,'Data_D3','dataset_stats_legacy150.npz');
if ~isfile(stats), stats=fullfile(root,'Data3','dataset_stats_legacy150.npz'); end
assert(strcmp(file_hash(stats),'a4bcb0d064b88ddf2c2260f7cb22d284bb575b80a3dafe18a8c824333a96e239'), ...
    'The original IAC normalization must be used.');
% Make the event converter available even from a fresh MATLAB session.
snn_path=fullfile(root,'SNN');
if count(py.sys.path,snn_path)==0, insert(py.sys.path,int32(0),snn_path); end
options=struct('families',{{'impulse'}}, ...
    'controllers',{{'validation_PD','initial_weights'}},'prepare_only',prepare_only);
fprintf('%d paired scenarios (%d simulations), seeds %d--%d.\n', ...
    num_pairs,2*num_pairs,first_seed,first_seed+num_pairs-1);
run_dir=run_neuralD_rl('compare_families',num_pairs,'','',first_seed,options);
end

function h=file_hash(path)
fid=fopen(path,'rb'); assert(fid>=0,'Cannot read %s',path);
cleanup=onCleanup(@()fclose(fid)); bytes=fread(fid,Inf,'*uint8');
digest=java.security.MessageDigest.getInstance('SHA-256'); digest.update(bytes);
h=lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
end
