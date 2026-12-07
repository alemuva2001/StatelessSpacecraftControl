function results=analyze_generalization_campaigns(visible)
%ANALYZE_GENERALIZATION_CAMPAIGNS Audit and evaluate 2700 saved paired cases.
% Primary: MonteCarlo, 500 pairs/group. Extension: seven 100-pair bands.
% No Simulink execution; all recovery metrics are recomputed at 0.5 deg.
% Numerical screening is diagnostic, not an integrator convergence proof.
if nargin<1,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));addpath(fullfile(root,'Simulation'));
out=fullfile(root,'Generated','outputs','generalization_thesis');if ~isfolder(out),mkdir(out);end
provenance=jsondecode(fileread(fullfile(out,'checkpoint_replay_identification.json')));
assert(provenance.matched_all_bands && provenance.matched_main_campaign, ...
    'Complete checkpoint output-replay identification first.');
groups={'velocity','attitude','inertia','perturbation'};
bands={'velocity_02_05','velocity_05_10','attitude_90','inertia_low','inertia_high','perturbation_x2','perturbation_x4'};
band_groups={'velocity','velocity','attitude','inertia','inertia','perturbation','perturbation'};
config=cell(1,11);
for k=1:4
    config{k}=struct('campaign','Main','group',groups{k},'band',groups{k},'expected',500, ...
        'neural_folder',fullfile(root,'MonteCarlo',groups{k},'NeuralD'), ...
        'pd_folder',fullfile(root,'MonteCarlo',groups{k},'PD'));
end
for k=1:7
    nf=dir(fullfile(root,'Generated','outputs','neurald_limits',bands{k},'**','ep_*_states.mat'));
    pf=dir(fullfile(root,'Generated','outputs','neurald_limits_pd',bands{k},'**','ep_*_states.mat'));
    assert(~isempty(nf) && ~isempty(pf));
    config{k+4}=struct('campaign','Extended','group',band_groups{k},'band',bands{k},'expected',100, ...
        'neural_folder',fullfile(root,'Generated','outputs','neurald_limits',bands{k}), ...
        'pd_folder',fullfile(root,'Generated','outputs','neurald_limits_pd',bands{k}));
end
rows=cell(1,5400);index=0;pair_index=0;audits=cell(1,2700);
for k=1:numel(config)
    cfg=config{k};nn=dir(fullfile(cfg.neural_folder,'**','ep_*_states.mat'));
    pd=dir(fullfile(cfg.pd_folder,'**','ep_*_states.mat'));
    assert(numel(nn)==cfg.expected && numel(pd)==cfg.expected,'Unexpected case count in %s.',cfg.band);
    nn_ids=arrayfun(@(f)file_id(f.name),nn);pd_ids=arrayfun(@(f)file_id(f.name),pd);
    assert(numel(unique(nn_ids))==cfg.expected && isequal(sort(nn_ids),sort(pd_ids)));
    for j=1:numel(nn)
        a_file=fullfile(nn(j).folder,nn(j).name);pidx=find(pd_ids==nn_ids(j),1);
        b_file=fullfile(pd(pidx).folder,pd(pidx).name);
        a=load(a_file);b=load(b_file);check_pair(a,b,cfg.group);
        pair_index=pair_index+1;
        r_nn=measure(a,a_file,cfg,'NeuralD');r_pd=measure(b,b_file,cfg,'PD');
        review=r_nn.NumericalReview || r_pd.NumericalReview;
        r_nn.PairReview=review;r_pd.PairReview=review;
        r_nn.PairID=pair_index;r_pd.PairID=pair_index;
        index=index+1;rows{index}=r_pd;index=index+1;rows{index}=r_nn;
        audits{pair_index}=struct('PairID',pair_index,'Campaign',string(cfg.campaign),'Band',string(cfg.band), ...
            'Episode',nn_ids(j),'PDSource',string(b_file),'NeuralSource',string(a_file),'Matched',true,'PairReview',review);
    end
    fprintf('Audited %s / %s: %d matched scenarios.\n',cfg.campaign,cfg.band,cfg.expected);
end
assert(index==5400 && pair_index==2700);
episodes=struct2table([rows{:}]);pairing=struct2table([audits{:}]);
[summary,statistics]=summaries(episodes);
results=struct('episodes',episodes,'pairing',pairing,'summary',summary,'statistics',statistics, ...
    'root',root,'configs',{config},'checkpoint_replay',provenance,'recovery_threshold_deg',.5, ...
    'hold_s',2,'quaternion_norm_review_threshold',1e-3);
save(fullfile(out,'generalization_results.mat'),'results','-v7');
writetable(episodes,fullfile(out,'per_episode.csv'));writetable(pairing,fullfile(out,'pairing_audit.csv'));
writetable(summary,fullfile(out,'campaign_summary.csv'));writetable(statistics,fullfile(out,'metric_statistics.csv'));
writetable(episodes(episodes.NumericalReview,:),fullfile(out,'numerical_review_cases.csv'));
write_report(results,out);
plot_generalization_campaigns(results,visible);
disp(summary(:,{'Campaign','Band','Controller','Cases','MatchedCleanPairs','Recovered05Clean','PairsForReview'}));
end

function id=file_id(name)
token=regexp(name,'ep_(\d+)_states.mat','tokens','once');id=str2double(token{1});
end

function check_pair(a,b,group)
pa=a.meta.parameters;pb=b.meta.parameters;
assert(pa.NeuralD==1 && pb.NeuralD==0 && pa.NeuralP==0 && pb.NeuralP==0 && pa.Ideal==1 && pb.Ideal==1);
assert(strcmp(string(a.meta.selected_groups),group) && strcmp(string(b.meta.selected_groups),group));
assert(a.meta.episode==b.meta.episode && a.meta.episode_seed==b.meta.episode_seed);
for key={'q_0','I','Kp','Kd','stars','s_intensity','p_time','p_val','dt','dt_control'}
    x=double(pa.(key{1}));y=double(pb.(key{1}));
    assert(isequal(size(x),size(y)) && all(abs(x-y)<=1e-12+1e-10*abs(x),'all'), ...
        'Unmatched %s for %s episode %d.',key{1},group,a.meta.episode);
end
assert(isequal(a.time(:),b.time(:)) && isequal(a.meta.w0(:),b.meta.w0(:)));
assert(abs(a.meta.last_disturbance_end-b.meta.last_disturbance_end)<1e-9);
end

function r=measure(d,path,cfg,controller)
p=d.meta.parameters;t=double(d.time(:));q=double(d.q_sim);w=double(d.omega_sim);
tau=double(d.torque_total);derivative=double(d.torque_applied_d);
r=struct('Campaign',string(cfg.campaign),'Group',string(cfg.group),'Band',string(cfg.band), ...
    'Controller',string(controller),'Episode',double(d.meta.episode),'Seed',double(d.meta.episode_seed), ...
    'Source',string(path),'PairID',NaN,'PairReview',false);
numeric={'Peak_deg','Residual_deg','Final_deg','Recovery05_s','Recovery5_s','MaxTorque_mNm','Effort_Nm2s', ...
    'ResidualSpeedRMS_rad_s','NormError','PeakSpeed_rad_s','TorqueContractError_Nm'};
for key=numeric,r.(key{1})=NaN;end
r.Recovered05=false;r.Recovered5=false;r.FinitePhysical=false;r.NumericalReview=true;
r.ReviewReason="incomplete_or_nonfinite_physical_signals";
r.Ideal=double(p.Ideal);r.Stars=size(p.stars,1);r.Step_s=double(p.dt);r.LastEnd_s=double(d.meta.last_disturbance_end);
r.InitialSpeed_rad_s=norm(double(d.meta.w0));ref=double(p.q_0(:));ref=ref/norm(ref);
r.InitialOrientation_deg=rad2deg(2*acos(min(1,abs(ref(1)))));
I=double(p.I);moments=diag(I);r.Ix=moments(1);r.Iy=moments(2);r.Iz=moments(3);
r.TraceRatio=trace(I)/.018;r.InertiaCondition=cond(I);
assert(all(moments>0) && all(2*moments<=sum(moments)+1e-12),'Nonphysical inertia.');
r.PeakDisturbance_mNm=max(vecnorm(double(p.p_val),2,1))*1e3;
pt=double(p.p_time(:));pv=double(p.p_val);
impulse=sum(abs(pv(:,1:end-1)).*diff(pt).',2);
r.AbsoluteImpulse_mNms=sum(impulse)*1e3;
r.EKFFinite=all(isfinite(d.omega_estimated),'all');
r.StoredRecoveryThreshold_deg=double(d.meta.recovery_threshold_deg);
r.FilterTau_s=NaN;r.FilterAlpha=NaN;r.FilterDelay_steps=0;
if strcmp(controller,'NeuralD')
    f=d.meta.derivative_filter;r.FilterTau_s=double(f.tau_f);r.FilterAlpha=double(f.alpha_f);
    num=double(f.numerator(:));r.FilterDelay_steps=find(num~=0,1)-1;
    assert(abs(r.FilterAlpha-exp(-1))<1e-10 && r.FilterDelay_steps==1);
end
bytes=typecast(double([p.stars(:);p.s_intensity(:)]),'uint8');h=java.security.MessageDigest.getInstance('SHA-256');h.update(bytes);
r.SceneHash=string(lower(reshape(dec2hex(typecast(h.digest(),'uint8'),2).',1,[])));
% Geometric count at t=0; this is not centroid-detection availability.
v=ref(2:4);cross_v=[0 -v(3) v(2);v(3) 0 -v(1);-v(2) v(1) 0];
R=(ref(1)^2-dot(v,v))*eye(3)+2*(v*v.')+2*ref(1)*cross_v;
camera=double(p.stars)*R;u=round(221.7025033688163*camera(:,1)./camera(:,3)+128);
vv=round(221.7025033688163*camera(:,2)./camera(:,3)+128);
r.InitialGeometricVisibleStars=nnz(camera(:,3)>0 & u>=1 & u<=256 & vv>=1 & vv<=256);
ok=numel(t)==1201 && isequal(size(q),[1201 4]) && isequal(size(w),[1201 3]) ...
    && isequal(size(tau),[1201 3]) && isequal(size(derivative),[1201 3]) ...
    && all(isfinite([t;q(:);w(:);tau(:);derivative(:)])) && all(abs(diff(t)-.1)<1e-8) ...
    && abs(t(end)-120)<1e-8 && all(vecnorm(q,2,2)>0);
if ~ok,return;end
r.FinitePhysical=true;r.NormError=max(abs(vecnorm(q,2,2)-1));
r.TorqueContractError_Nm=max(abs(tau-d.torque_applied_p-derivative),[],'all');
contract=r.TorqueContractError_Nm<=1e-9+1e-10*max(abs(tau),[],'all');
r.NumericalReview=r.NormError>1e-3 || ~contract;r.ReviewReason="";
if r.NormError>1e-3,r.ReviewReason="quaternion_norm_requires_integration_review";end
if ~contract,r.ReviewReason=r.ReviewReason+" torque_decomposition";end
m=evaluate_control_episode(t,q,ref,tau,derivative,r.LastEnd_s);
r.Peak_deg=m.peak_deg;r.Residual_deg=m.residual_deg;r.Final_deg=m.final_deg;
r.Recovered05=m.recovered_05deg;r.Recovery05_s=m.recovery_05deg_s;
r.Recovered5=m.recovered;r.Recovery5_s=m.recovery_s;
r.MaxTorque_mNm=m.Ttotal_peak_norm*1e3;r.Effort_Nm2s=m.J_total;
speed=vecnorm(w,2,2);r.PeakSpeed_rad_s=max(speed);r.ResidualSpeedRMS_rad_s=sqrt(mean(speed(t>=t(end)-5).^2));
end

function [summary,statistics]=summaries(e)
keys=unique(e(:,{'Campaign','Band'}),'rows','stable');s={};stats={};controllers={'PD','NeuralD'};
fields={'Peak_deg','Recovery05_s','Residual_deg','MaxTorque_mNm','Effort_Nm2s'};
for k=1:height(keys)
    for c=1:2
        x=e(e.Campaign==keys.Campaign(k) & e.Band==keys.Band(k) & e.Controller==controllers{c},:);
        clean=x(~x.PairReview,:);
        s{end+1}=struct('Campaign',keys.Campaign(k),'Band',keys.Band(k),'Controller',string(controllers{c}), ...
            'Cases',height(x),'MatchedCleanPairs',height(clean),'Recovered05Clean',nnz(clean.Recovered05), ...
            'NotRecovered05Clean',nnz(~clean.Recovered05),'PairsForReview',nnz(x.PairReview), ...
            'OwnNumericalWarnings',nnz(x.NumericalReview),'RawRecovered05',nnz(x.Recovered05), ...
            'RawRecovered5',nnz(x.Recovered5),'EKFNonfinite',nnz(~x.EKFFinite),'UniqueScenes',numel(unique(x.SceneHash))); %#ok<AGROW>
        for j=1:numel(fields)
            values=clean.(fields{j});values=values(isfinite(values));
            if isempty(values),av=NaN;sd=NaN;mx=NaN;else,av=mean(values);sd=std(values,0);mx=max(values);end
            stats{end+1}=struct('Campaign',keys.Campaign(k),'Band',keys.Band(k),'Controller',string(controllers{c}), ...
                'Metric',string(fields{j}),'Count',numel(values),'Mean',av,'StandardDeviation',sd,'Maximum',mx); %#ok<AGROW>
        end
    end
end
summary=struct2table([s{:}]);statistics=struct2table([stats{:}]);
end

function write_report(r,out)
fid=fopen(fullfile(out,'README.txt'),'w');cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'2700 paired saved scenarios: Main MonteCarlo 4 x 500; Extended limits 7 x 100. 5400 simulations.\n');
fprintf(fid,'Ideal=1: feedback uses true attitude/rate. Neural derivative output has tau=0.1 s filter and one-sample delay. Conventional P+gyro remain active.\n');
fprintf(fid,'These are distinct from the nominal EKF-in-feedback 100-case chapter comparison. No resimulation performed.\n');
fprintf(fid,'Weights identified by causal replay of stored event inputs among saved candidates; see checkpoint_replay_identification.json. This is inferred provenance, not a historically stored hash.\n');
fprintf(fid,'Main uses one fixed 200-star catalog. Extended uses distinct catalogs per episode. Do not interpret the pooled plots as an isolated change in one scalar.\n');
fprintf(fid,'Recovery recomputed at 0.5 deg, staying inside until horizon with >=2 s observed. Time measured from END of last disturbance. Original stored 5-degree outcomes also retained.\n');
fprintf(fid,'Norm error >1e-3 is a diagnostic screen, not proof of numerical convergence below it. Flagged pairs are not classified as physical failures.\n');
fprintf(fid,'A pair is screened out of clean metrics when either member needs review. Counts and source files are retained, including valid PD counterparts. Summary gray category denotes pairs needing review.\n');
fprintf(fid,'Nonfinite EKF estimates alone are not an exclusion because Ideal=1; actual physical signals and applied torques are checked.\n');
fprintf(fid,'Angular residual: mean final 5 s. Effort: ZOH integral of total applied torque squared. Sample SD uses N-1; recovery times include recovered clean cases only.\n');
fprintf(fid,'Parameter figures use the main campaign only. Crosses indicate non-recovery by the permanence criterion; their mean final-5-s residual can still be below 0.5 deg. Binned lines summarize finite samples, not a fitted operating boundary.\n');
fprintf(fid,'AbsoluteImpulse_mNms is the sum across axes of integrals of ABSOLUTE torque, not the norm of signed net impulse.\n');
fprintf(fid,'InitialOrientation_deg is orientation relative to inertial identity, not initial pointing error; the reference equals q(0).\n');
fprintf(fid,'No combined-variation scenarios found. No universal hard operating threshold is inferred from these finite random samples.\n');
fprintf(fid,'Primary clean pairs: %d; extended clean pairs: %d.\n', ...
    nnz(r.pairing.Campaign=="Main" & ~r.pairing.PairReview),nnz(r.pairing.Campaign=="Extended" & ~r.pairing.PairReview));
end
