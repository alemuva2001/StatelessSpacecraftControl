function plot_generalization_campaigns(results,visible,scope)
%PLOT_GENERALIZATION_CAMPAIGNS Main 2000-pair campaign and separate limits.
if nargin<2,visible='on';end
if nargin<3,scope='all';end
assert(ismember(string(scope),["all","parameters","attitude"]),'Unknown plot scope.');
root=results.root;addpath(fullfile(root,'Simulation'));
out=fullfile(root,'Generated','outputs','generalization_thesis');
figout=fullfile(root,'Generated','Thesis_Draft_Figures');s=thesis_plot_style;
if strcmp(scope,'all')
    recovery_summary(results.summary,"Main",'MonteCarloRecoverySummary',figout,s,visible);
    recovery_summary(results.summary,"Extended",'ExtendedOperatingLimitsRecovery',figout,s,visible);
end
e=results.episodes;
specs={
    'velocity','InitialSpeed_rad_s',[0 .05 .1 .15 .2], 'Initial angular speed $[\mathrm{rad/s}]$','MonteCarloVelocityGeneralization';
    'attitude','InitialOrientation_deg',0:10:80, 'Initial orientation angle $[\mathrm{deg}]$','MonteCarloAttitudeGeneralization';
    'inertia','TraceRatio',[.2 .5 1 2 3 4 5.2], '$\mathrm{tr}(\mathbf I)/\mathrm{tr}(\mathbf I_0)$','MonteCarloInertiaGeneralization';
    'perturbation','AbsoluteImpulse_mNms',0:1:8, 'Absolute angular impulse $[\mathrm{mN\,m\,s}]$','MonteCarloDisturbanceGeneralization'};
for k=1:size(specs,1)
    if strcmp(scope,'attitude') && ~strcmp(specs{k,1},'attitude'),continue;end
    subset=e(e.Campaign=="Main" & e.Group==specs{k,1} & ~e.PairReview,:);
    rate_response(subset,specs{k,2},specs{k,3},specs{k,4},specs{k,5},out,figout,s,visible);
end
if strcmp(scope,'all')
    operating_examples(results,out,figout,s,visible);
    write_compact_tables(results,out);
end
end

function recovery_summary(summary,campaign,name,figout,s,visible)
x=summary(summary.Campaign==campaign,:);
[fig,tl,ax]=thesis_figure(1,1,char(campaign+" recovery outcomes"),s,visible);
fig.Position(4)=max(11,.85*height(x)+3);
values=[x.Recovered05Clean x.NotRecovered05Clean x.PairsForReview]./x.Cases*100;
h=barh(ax,1:height(x),values,'stacked','BarWidth',.8);
palette=[s.colors.retrained;s.colors.failure; .65 .65 .65];
for j=1:3,h(j).FaceColor=palette(j,:);h(j).EdgeColor='none';end
labels=strings(height(x),1);
for j=1:height(x),labels(j)=band_label(x.Band(j))+": "+x.Controller(j);end
set(ax,'YDir','reverse','YTick',1:height(x),'YTickLabel',labels);
xlim(ax,[0 100]);ax.XTick=0:25:100;ylim(ax,[.3 height(x)+.7]);
xlabel(ax,'Scenarios $[\%]$','FontSize',s.label_font);
lg=legend(ax,h,{'Recovered','Not recovered','Review'},'Orientation','horizontal', ...
    'Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(figout,name),s);
end

function rate_response(e,field,edges,x_label,name,out,figout,s,visible)
% Within the MAIN campaign only: no pooling with changing star-field policy.
controllers={'PD','NeuralD'};colors=[s.colors.PD;s.colors.retrained];
centers=(edges(1:end-1)+edges(2:end))/2;rates=NaN(numel(centers),2);support=zeros(size(rates));rows={};
for c=1:2
    d=e(e.Controller==controllers{c},:);id=discretize(d.(field),edges);
    assert(all(~isnan(id)),'A realized parameter lies outside the plotted bins.');
    for j=1:numel(centers)
        mask=id==j;support(j,c)=nnz(mask);rec=nnz(d.Recovered05(mask));
        if support(j,c)>0,rates(j,c)=100*rec/support(j,c);end
        rows{end+1}=struct('Controller',string(controllers{c}),'Lower',edges(j),'Upper',edges(j+1), ...
            'Scenarios',support(j,c),'Recovered',rec,'RecoveryPercent',rates(j,c)); %#ok<AGROW>
    end
end
assert(isequal(support(:,1),support(:,2)),'Bins do not contain matched control populations.');
writetable(struct2table([rows{:}]),fullfile(out,[name '_bins.csv']));
[fig,tl,ax]=thesis_figure(2,1,name,s,visible);fig.Position(4)=12;
handles=gobjects(1,4);
for c=1:2
    handles(c)=plot(ax(1),centers,rates(:,c),'-o','Color',colors(c,:),'LineWidth',s.line_width,'MarkerSize',5);
    d=e(e.Controller==controllers{c},:);rec=d.Recovered05;
    scatter(ax(2),d.(field)(rec),d.Residual_deg(rec),18,'o','MarkerEdgeColor',colors(c,:), ...
        'MarkerFaceColor',colors(c,:),'MarkerFaceAlpha',.25,'HandleVisibility','off');
    scatter(ax(2),d.(field)(~rec),d.Residual_deg(~rec),28,'x','MarkerEdgeColor',colors(c,:), ...
        'LineWidth',1,'HandleVisibility','off');
end
handles(3)=plot(ax(1),NaN,NaN,'kx','MarkerSize',6,'LineWidth',1);
handles(4)=plot(ax(1),NaN,NaN,'k--','LineWidth',1);
yline(ax(2),.5,'k--','LineWidth',1,'HandleVisibility','off');
ylabel(ax(1),'Recovery $[\%]$','FontSize',s.label_font);ylim(ax(1),[0 105]);
ylabel(ax(2),{'Mean residual';'$[\mathrm{deg}]$'},'FontSize',s.label_font);
ylim(ax(2),[0 max(1,1.08*max(e.Residual_deg))]);
if strcmp(field,'InitialOrientation_deg')
    % Display-only crop: retain the 11.275-degree case in all data and rates.
    ylim(ax(2),[0 4]);
end
for j=1:2
    xlim(ax(j),[edges(1) edges(end)]);
    if j<2,ax(j).XTickLabel=[];end
end
linkaxes(ax,'x');xlabel(ax(2),x_label,'FontSize',s.label_font);
lg=legend(ax(1),handles,{'PD','NeuralD','Not recovered','$0.5^\circ$'},'NumColumns',2, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(figout,name),s);
end

function operating_examples(r,out,figout,s,visible)
e=r.episodes;
% Explicit failure examples, not representative or used for recovery rates.
valid=e.Controller=="NeuralD" & e.Campaign=="Extended" & e.Group=="velocity" & ~e.PairReview & ~e.Recovered05;
pool=e(valid,:);assert(~isempty(pool));[~,idx]=max(pool.Residual_deg);failure=pool(idx,:);
warnings=e(e.Controller=="NeuralD" & e.NumericalReview & isfinite(e.NormError),:);
assert(~isempty(warnings));[~,idx]=max(warnings.NormError);numerical=warnings(idx,:);
[fig,tl,ax]=thesis_figure(2,1,'Operating failure and numerical review',s,visible);fig.Position(4)=14;
selected={failure,numerical};records=cell(1,2);handles=gobjects(1,2);
for k=1:2
    nn=load(char(selected{k}.Source));paired=e(e.PairID==selected{k}.PairID & e.Controller=="PD",:);
    assert(height(paired)==1);pd=load(char(paired.Source));t=nn.time(:);
    if k==1
        [~,yn]=evaluate_control_episode(t,nn.q_sim,nn.meta.parameters.q_0,nn.torque_total, ...
            nn.torque_applied_d,nn.meta.last_disturbance_end);
        [~,yp]=evaluate_control_episode(t,pd.q_sim,pd.meta.parameters.q_0,pd.torque_total, ...
            pd.torque_applied_d,pd.meta.last_disturbance_end);
        ylabel(ax(k),'Pointing error $[\mathrm{deg}]$','FontSize',s.label_font);
        title(ax(k),sprintf('Non-recovery: episode %d, $\\|\\omega_0\\|=%.3f$ rad/s', ...
            selected{k}.Episode,selected{k}.InitialSpeed_rad_s),'FontSize',s.tick_font);
        yline(ax(k),.5,'k--','LineWidth',1,'HandleVisibility','off');
    else
        yn=vecnorm(nn.q_sim,2,2);yp=vecnorm(pd.q_sim,2,2);
        set(ax(k),'YScale','log');ylabel(ax(k),'$\|\mathbf q\|_2$','FontSize',s.label_font);
        title(ax(k),sprintf('Numerical review: low-inertia episode %d',selected{k}.Episode),'FontSize',s.tick_font);
        yline(ax(k),1,'k--','LineWidth',1,'HandleVisibility','off');
    end
    hp=plot(ax(k),t,yp,'Color',s.colors.PD,'LineWidth',s.line_width);
    hn=plot(ax(k),t,yn,'Color',s.colors.retrained,'LineWidth',s.line_width);
    if k==1,handles=[hp hn];end
    onsets=unique(nn.meta.applied_parameters.excitation_info.start_times(:));
    for onset=onsets.'
        xline(ax(k),onset,s.lines.disturbance,'Color',s.colors.disturbance, ...
            'LineWidth',s.marker_width,'HandleVisibility','off');
    end
    xlim(ax(k),[0 120]);ax(k).XTick=0:20:120;
    records{k}=struct('kind',string(k),'NeuralD',selected{k},'PD',paired,'time_s',t,'PD_signal',yp,'NeuralD_signal',yn);
end
ax(1).XTickLabel=[];linkaxes(ax,'x');xlabel(ax(2),'Time $[\mathrm{s}]$','FontSize',s.label_font);
lg=legend(ax(1),handles,{'PD','NeuralD'},'Orientation','horizontal','Box','off', ...
    'Interpreter',s.interpreter,'FontSize',s.legend_font);lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(figout,'OperatingLimitsExamples'),s);
save(fullfile(out,'selected_operating_examples.mat'),'records');
writetable([failure;numerical],fullfile(out,'selected_operating_examples.csv'));
end

function write_compact_tables(r,out)
campaigns={'Main','Extended'};names={'MainGeneralizationPerformance','ExtendedGeneralizationPerformance'};
for k=1:2
    x=r.summary(r.summary.Campaign==campaigns{k},:);
    fid=fopen(fullfile(out,[names{k} '.tex']),'w');cleanup=onCleanup(@()fclose(fid));
    fprintf(fid,'\\begin{table}[H]\n\\centering\n\\small\n');
    fprintf(fid,'\\caption{%s campaign performance on matched pairs passing the numerical screen. Recovery threshold: $0.5^\\circ$.}\n',campaigns{k});
    fprintf(fid,'\\label{tab:%s}\n\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n',names{k});
    fprintf(fid,'Group & Controller & Recovered/eligible & Residual [$^\\circ$] & Recovery [s] & Effort [$10^{-6}(\\mathrm{N\\,m})^2s$] \\\\\n\\midrule\n');
    for j=1:height(x)
        stats=r.statistics(r.statistics.Campaign==x.Campaign(j) & r.statistics.Band==x.Band(j) ...
            & r.statistics.Controller==x.Controller(j),:);
        residual=stats.Mean(stats.Metric=="Residual_deg");recovery=stats.Mean(stats.Metric=="Recovery05_s");
        effort=stats.Mean(stats.Metric=="Effort_Nm2s")*1e6;
        if isnan(recovery),rec='---';else,rec=sprintf('%.2f',recovery);end
        fprintf(fid,'%s & %s & %d/%d & %.3f & %s & %.3f \\\\\n',band_label(x.Band(j)),x.Controller(j), ...
            x.Recovered05Clean(j),x.MatchedCleanPairs(j),residual,rec,effort);
    end
    fprintf(fid,'\\bottomrule\n\\end{tabular}\n\\end{table}\n');
    clear cleanup
end
end

function text=band_label(band)
switch char(band)
    case 'velocity',text="Velocity";
    case 'attitude',text="Attitude";
    case 'inertia',text="Inertia";
    case 'perturbation',text="Disturbances";
    case 'velocity_02_05',text="Speed 0.2--0.5";
    case 'velocity_05_10',text="Speed 0.5--1.0";
    case 'attitude_90',text="Attitude +/-90 deg";
    case 'inertia_low',text="Low inertia";
    case 'inertia_high',text="High inertia";
    case 'perturbation_x2',text="Disturbances x2";
    case 'perturbation_x4',text="Disturbances x4";
    otherwise,text=string(band);
end
end
