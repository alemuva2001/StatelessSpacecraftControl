function results = analyze_neurald_closed_loop(visible,source)
%ANALYZE_NEURALD_CLOSED_LOOP Paired archived IAC/PD impulse experiments.
% No simulation, training, outcome filtering or interpolation is performed.
% Run: addpath('Generated/Graficas_Draft'); analyze_neurald_closed_loop('off')
if nargin<1, visible='on'; end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Simulation'));
if nargin<2
    source=fullfile(root,'Simulation','RL_runs','20261111_022800_031');
end
out=fullfile(root,'Generated','outputs','neurald_closed_loop');
figout=fullfile(root,'Generated','Thesis_Draft_Figures');
if ~isfolder(out), mkdir(out); end
manifest=jsondecode(fileread(fullfile(source,'manifest.json')));
expected='1d520d90a46b6e0675ebbb2813efcb93aea113b75de6e20bdf60ab0cd052af52';
assert(strcmp(manifest.checkpoint_sha256,expected));
assert(strcmp(sha256(fullfile(source,'initial_weights.pth')),expected));
assert(strcmp(sha256(fullfile(root,'SNN','Derivative','Weights','IAC','best_model.pth')),expected));
assert(strcmp(sha256(fullfile(source,'initial_stats.npz')),manifest.stats_sha256));
protocol=load(fullfile(source,'final_protocol.mat'));
expected_seeds=sort(double(protocol.protocol.seeds(:)));
number_of_pairs=numel(expected_seeds);
assert(number_of_pairs>=1 && numel(unique(expected_seeds))==number_of_pairs);
files=dir(fullfile(source,'episode_*.mat'));
selected={};
for i=1:numel(files)
    d=load(fullfile(source,files(i).name));
    if strcmp(d.p.evaluation_family,'impulse') && ...
            ismember(d.entry.phase,{'validation_PD','initial_weights'})
        d.source_file=files(i).name;
        selected{end+1}=d; %#ok<AGROW>
    end
end
seeds=unique(cellfun(@(d)double(d.entry.seed),selected));
assert(isequal(seeds(:),expected_seeds) && numel(selected)==2*number_of_pairs, ...
    'Incomplete paired impulse evaluation: all protocol seeds must have both controllers.');
rows=struct([]); pair_cells=cell(1,numel(seeds)); episode=0;
for n=1:numel(seeds)
    same=selected(cellfun(@(d)d.entry.seed==seeds(n),selected));
    assert(numel(same)==2 && sum(cellfun(@(d)strcmp(d.entry.phase,'validation_PD'),same))==1 ...
        && sum(cellfun(@(d)strcmp(d.entry.phase,'initial_weights'),same))==1,'Duplicate or missing controller.');
    pd=same{find(cellfun(@(d)strcmp(d.entry.phase,'validation_PD'),same),1)};
    nn=same{find(cellfun(@(d)strcmp(d.entry.phase,'initial_weights'),same),1)};
    % Includes exact initial conditions, catalog, intensities, gains, EKF
    % parameters, disturbance samples/times and camera/event parameters.
    assert(isequaln(pd.p,nn.p),'Scenario mismatch for seed %d.',seeds(n));
    assert(isequal(pd.time,nn.time) && isequal(pd.reference,nn.reference));
    assert(pd.p.Ideal==0 && pd.p.alpha_f==0,'Require EKF feedback without D filtering.');
    assert(all(abs(pd.p.excitation_info.durations-.1)<1e-10,'all'));
    assert(max(abs(pd.applied-pd.target),[],'all')<1e-12,'PD selector not active.');
    last_end=pd.p.excitation_info.last_disturbance_end;
    assert(last_end<=90+1e-9);
    pair=struct; pair.seed=seeds(n); pair.last_disturbance_end=last_end;
    pair.num_stars=pd.p.num_stars; pair.parameters=pd.p;
    pair.PD_source=pd.source_file; pair.Hybrid_source=nn.source_file;
    datasets={pd,nn}; names={'PD','Hybrid'};
    for c=1:2
        d=datasets{c}; t=d.time(:);
        assert(abs(t(1))<1e-9 && abs(t(end)-120)<1e-8 && numel(t)==1201);
        assert(all(abs(diff(t)-.1)<1e-8));
        [m,angle]=evaluate_control_episode(t,d.q,d.reference,d.torque_total,d.applied,last_end);
        trace=struct('time',t,'angle_deg',angle,'q',d.q,'omega',d.omega, ...
            'torque_total_Nm',d.torque_total,'derivative_Nm',d.applied);
        pair.(names{c})=trace;
        episode=episode+1;
        rows(episode).Seed=seeds(n); rows(episode).Controller=string(names{c});
        rows(episode).Stars=pd.p.num_stars; rows(episode).LastDisturbanceEnd_s=last_end;
        rows(episode).MaximumPointingError_deg=m.peak_deg;
        rows(episode).Recovered=m.recovered_05deg;
        rows(episode).RecoveryTime_s=m.recovery_05deg_s;
        rows(episode).ResidualPointingError_deg=m.residual_deg;
        rows(episode).MaximumTorqueNorm_mNm=1e3*m.Ttotal_peak_norm;
        rows(episode).QuadraticControlEffort_Nm2s=m.J_total;
        rows(episode).DerivativeClippedSamples=sum(any(abs(d.applied)>=1e-3-1e-12,2));
    end
    pair_cells{n}=pair;
end
pairs=[pair_cells{:}];
per_episode=struct2table(rows);
assert(all(per_episode.DerivativeClippedSamples==0),'Unexpected derivative clipping; document before publishing.');
metrics={'MaximumPointingError_deg','RecoveryTime_s','ResidualPointingError_deg', ...
    'MaximumTorqueNorm_mNm','QuadraticControlEffort_Nm2s'};
summary_rows=struct([]); row=0;
for j=1:numel(metrics)
    for c=1:2
        name=names{c}; values=per_episode.(metrics{j})(per_episode.Controller==name);
        values=values(isfinite(values));
        row=row+1; summary_rows(row).Metric=string(metrics{j});
        summary_rows(row).Controller=string(name); summary_rows(row).Count=numel(values);
        if isempty(values), av=NaN; sd=NaN; mx=NaN;
        else, av=mean(values); sd=std(values,0); mx=max(values); end
        summary_rows(row).Mean=av; summary_rows(row).StandardDeviation=sd;
        summary_rows(row).Maximum=mx;
    end
end
summary=struct2table(summary_rows);
% Joint centrality of BOTH responses, without conditioning on recovery.
% Use log RMS pointing error over the full episode, normalized by the
% median absolute deviation per controller; ties use the first sorted seed.
rms_error=zeros(numel(pairs),2);
for n=1:numel(pairs)
    for c=1:2, rms_error(n,c)=sqrt(mean(pairs(n).(names{c}).angle_deg.^2)); end
end
log_rms=log(rms_error); center=median(log_rms,1);
scale=median(abs(log_rms-center),1); scale(scale==0)=1;
selection_score=sum(((log_rms-center)./scale).^2,2);
[~,representative]=min(selection_score);
results=struct('pairs',pairs,'per_episode',per_episode,'summary',summary, ...
    'representative_index',representative,'source_run',source,'weights_sha256',expected, ...
    'normalization_sha256',manifest.stats_sha256,'archived_protocol',protocol, ...
    'representative_rms_deg',rms_error,'representative_selection_score',selection_score);
save(fullfile(out,'paired_results.mat'),'results','-v7');
writetable(per_episode,fullfile(out,'per_episode.csv'));
writetable(summary,fullfile(out,'summary.csv'));
write_table(out,summary,per_episode);
s=thesis_plot_style;
p=pairs(representative);
plot_neurald_pointing_error(visible,results);

[fig,tl,ax]=thesis_figure(2,1,'Final recovery across paired episodes',s,visible);
fig.Position(4)=15;
% Log scale makes both sub-degree recovery and large failures legible.
% Exact zeros are omitted only on this log plot; all raw samples are saved.
positive=[]; xmax=0;
for n=1:numel(pairs)
    for c=1:2
        d=pairs(n).(names{c}); use=d.time>=pairs(n).last_disturbance_end-1e-9;
        tr=d.time(use)-pairs(n).last_disturbance_end; er=d.angle_deg(use);
        positive=[positive;er(er>0)]; %#ok<AGROW>
        xmax=max(xmax,max(tr));
    end
end
limits=[10^floor(log10(min(positive))), 10^ceil(log10(max(positive)))];
colors=[s.colors.PD;s.colors.NeuralD];
trace_alpha=min(.35,.35*sqrt(10/number_of_pairs));
for c=1:2
    set(ax(c),'YScale','log','YTick',10.^(log10(limits(1)):log10(limits(2))));
    for n=1:numel(pairs)
        d=pairs(n).(names{c}); use=d.time>=pairs(n).last_disturbance_end-1e-9;
        tr=d.time(use)-pairs(n).last_disturbance_end; er=d.angle_deg(use); er(er==0)=NaN;
        patch(ax(c),'XData',[tr;NaN],'YData',[er;NaN], ...
            'FaceColor','none','EdgeColor',colors(c,:),'EdgeAlpha',trace_alpha,'LineWidth',s.line_width);
    end
    yline(ax(c),.5,'k--','LineWidth',1.1);
    text(ax(c),.02,.94,names{c},'Units','normalized','Interpreter',s.interpreter, ...
        'FontSize',s.legend_font,'VerticalAlignment','top');
    xlim(ax(c),[0 xmax]); ylim(ax(c),limits);
    ylabel(ax(c),'Pointing error $[{}^\circ]$','FontSize',s.label_font);
end
xlabel(ax(2),'Time since last disturbance end $[\mathrm{s}]$','FontSize',s.label_font);
ax(1).XTickLabel=[]; linkaxes(ax,'xy');
htrace=plot(ax(1),NaN,NaN,'Color',[.45 .45 .45],'LineWidth',s.line_width);
hthreshold=plot(ax(1),NaN,NaN,'k--','LineWidth',1.1);
lg=legend(ax(1),[htrace hthreshold],{'Individual episodes','$0.5^\circ$ threshold'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(figout,'NeuralD_RecoveryEpisodes'),s);
fid=fopen(fullfile(out,'README.txt'),'w'); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'Source: %s\nOriginal IAC SHA256: %s\n',source,expected);
fprintf(fid,'%d paired impulse scenarios, seeds %d--%d. Ideal=0, no D filter, no training.\n', ...
    number_of_pairs,min(seeds),max(seeds));
fprintf(fid,'All scenario parameters match exactly within each pair, including stars and disturbance samples.\n');
fprintf(fid,'Stars vary between 100, 150 and 200; this is not a fixed-100-star experiment.\n');
fprintf(fid,'Archived hybrid evaluation clamps D to +/-1 mN m per component; no saved sample reaches this bound.\n');
fprintf(fid,'PD is identified by phase and applied==target, not p.NeuralD (shared scenario metadata).\n');
fprintf(fid,'Recovery: <=0.5 deg until horizon with >=2 s observed, relative to final disturbance END.\n');
fprintf(fid,'Residual: sample mean of final 5 s. Effort: ZOH integral of TOTAL control torque squared.\n');
fprintf(fid,'Std dev: sample standard deviation (N-1). Recovery statistics exclude unrecovered cases only.\n');
fprintf(fid,'Representative seed: %d, closest joint median log RMS (PD and Hybrid), scaled by median absolute deviation, no success filtering.\n',p.seed);
fprintf(fid,'Recovery figure: logarithmic ordinate, identical limits, alpha=%.4f, all %d cases per panel.\n',trace_alpha,number_of_pairs);
fprintf(fid,'Analysis only: saved simulations are not rerun or combined with previous experiments.\n');
disp(summary); fprintf('Representative seed %d\n',p.seed);
for c=1:2
    mask=per_episode.Controller==names{c};
    fprintf('%s recovered %d/%d\n',names{c},sum(per_episode.Recovered(mask)),sum(mask));
end
end

function h=sha256(path)
fid=fopen(path,'rb'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
bytes=fread(fid,Inf,'*uint8'); digest=java.security.MessageDigest.getInstance('SHA-256');
digest.update(bytes); h=lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
end

function write_table(out,t,episodes)
number_of_pairs=sum(episodes.Controller=="PD");
fid=fopen(fullfile(out,'table_NeuralD_ClosedLoop.tex'),'w'); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'\\begin{table}[H]\n\\centering\n');
fprintf(fid,'\\caption{Closed-loop performance across %d paired impulse scenarios.}\n',number_of_pairs);
fprintf(fid,'\\label{tab:NeuralD_ClosedLoop}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n');
fprintf(fid,'\\begin{tabular}{@{}llccc@{}}\n\\toprule\n');
fprintf(fid,'Metric & Controller & Mean & Std. Dev. & Maximum \\\\\n\\midrule\n');
labels={'Maximum pointing error [$^\circ$]','Recovery time [$\mathrm{s}$]', ...
    'Residual pointing error [$^\circ$]','Maximum torque norm [$\mathrm{mN\,m}$]', ...
    'Quadratic control effort [$(\mathrm{N\,m})^2\mathrm{s}$]'};
for j=1:5
    for c=1:2
        k=2*(j-1)+c; label=''; if c==1, label=labels{j}; end
        fprintf(fid,'%s & %s & %s & %s & %s \\\\\n',label,t.Controller(k), ...
            texnum(t.Mean(k),j),texnum(t.StandardDeviation(k),j),texnum(t.Maximum(k),j));
    end
end
fprintf(fid,'\\bottomrule\n\\end{tabular}\n\\end{table}\n\n');
fprintf(fid,'The PD controller recovers in $%d/%d$ episodes, while the hybrid controller recovers in $%d/%d$ episodes.\n', ...
    sum(episodes.Recovered(episodes.Controller=="PD")),number_of_pairs, ...
    sum(episodes.Recovered(episodes.Controller=="Hybrid")),number_of_pairs);
end

function s=texnum(x,metric)
if ~isfinite(x), s='---';
elseif metric==5
    exponent=floor(log10(abs(x))); s=sprintf('$%.3f\\times10^{%d}$',x/10^exponent,exponent);
else, s=sprintf('$%.3f$',x); end
end
