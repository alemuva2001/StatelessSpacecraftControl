function plot_ch06_neural_activity(results,visible,figout,out,include_grouped,include_temporal)
%PLOT_CH06_NEURAL_ACTIVITY Final-network time series and pooled activity bins.
% a_l: fraction firing >=once; f_l: spikes/(units*internal steps), not Hz.
if nargin<2,visible='on';end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<3,figout=fullfile(root,'Generated','Thesis_Draft_Figures');end
if nargin<4,out=fullfile(root,'Generated','outputs','chapter06');end
if nargin<5,include_grouped=true;end
if nargin<6,include_temporal=false;end % Temporal figure discarded by the author.
if ~isfolder(out),mkdir(out);end
p=results.scenarios(results.representative_index);d=p.Final;a=d.activity;s=thesis_plot_style;
layer_colors=s.colors.layers;
styles={'-','--','-.'};
if include_temporal
[fig,tl,ax]=thesis_figure(4,1,sprintf('Final neural activity - seed %d',p.seed),s,visible);
handles=gobjects(1,8);
positive_activity=a(:,1:8);positive_activity(positive_activity==0)=NaN;
handles(1)=plot(ax(1),d.time,positive_activity(:,1),'Color',s.colors.PD,'LineWidth',s.line_width);
handles(2)=plot(ax(1),d.time,positive_activity(:,2),'--','Color',s.colors.NeuralD,'LineWidth',s.line_width);
plot(ax(1),d.time(1),a(1,1),'o','Color',s.colors.PD,'MarkerSize',4,'HandleVisibility','off');
styles={'-','--','-.'};
for j=1:3
    handles(2+j)=plot(ax(2),d.time,positive_activity(:,j+2),styles{j},'Color',layer_colors(j,:),'LineWidth',s.line_width);
    plot(ax(3),d.time,positive_activity(:,j+5),styles{j},'Color',layer_colors(j,:),'LineWidth',s.line_width);
end
error=vecnorm(d.derivative_Nm-d.target_D_Nm,2,2)*1e3;
target=vecnorm(d.target_D_Nm,2,2)*1e3;
handles(6)=plot(ax(4),d.time,error,'Color',s.colors.error,'LineWidth',s.line_width);
handles(7)=plot(ax(4),d.time,target,'--','Color',s.colors.disturbance,'LineWidth',s.line_width);
ylabel(ax(1),'$\rho_p$','FontSize',s.label_font);
ylabel(ax(2),'$a_\ell$','FontSize',s.label_font);
ylabel(ax(3),'$f_\ell$','FontSize',s.label_font);
ylabel(ax(4),'Torque $[\mathrm{mN\,m}]$','FontSize',s.label_font);
for j=1:3,set(ax(j),'YScale','log');end
input_values=a(:,1:2);input_values=input_values(input_values>0);
layer_values=a(:,3:8);layer_values=layer_values(layer_values>0);
input_exponent=floor(log10(min(input_values)));
layer_exponent=floor(log10(min(layer_values)));
ylim(ax(1),[10^input_exponent 1]);
ax(1).YTick=10.^unique([input_exponent:2:0,0]);
for j=2:3
    ylim(ax(j),[10^layer_exponent 1]);
    ax(j).YTick=10.^unique([layer_exponent:2:0,0]);
end
onsets=unique(p.parameters.excitation_info.start_times(:));
for j=1:4
    xlim(ax(j),[0 120]);ax(j).XTick=0:20:120;
    if j<4,ax(j).XTickLabel=[];end
    for onset=onsets.'
        xline(ax(j),onset,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width,'HandleVisibility','off');
    end
end
handles(8)=plot(ax(1),NaN,NaN,s.lines.disturbance,'Color',s.colors.disturbance,'LineWidth',s.marker_width);
lg=legend(ax(1),handles,{'ON','OFF','$L_1$','$L_2$','$L_3$','$e_\tau$','$\|\tau_D\|$','Disturbance onset'}, ...
    'NumColumns',4,'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';linkaxes(ax,'x');xlabel(ax(4),'Time $[\mathrm{s}]$','FontSize',s.label_font);
thesis_export_figure(fig,tl,fullfile(figout,'EventNeuralActivity'),s);
writetable(array2table([d.time a(:,1:8) error target], ...
    'VariableNames',{'time_s','rho_on','rho_off','active_L1','active_L2','active_L3', ...
    'mean_spikes_L1','mean_spikes_L2','mean_spikes_L3','torque_error_mNm','target_norm_mNm'}), ...
    fullfile(out,'representative_neural_activity.csv'));
end
if ~include_grouped,return;end

% All final-network episodes use common positive-activity quantile bounds;
% exact zero is its own bin. Counts and episode support are reported.
data=results.activity;number_of_episodes=numel(unique(data(:,1)));
provisional=number_of_episodes<100;suffix='';
if provisional,suffix='_Provisional';end
rho=mean(data(:,3:4),2);positive=rho(rho>0);
assert(~isempty(positive),'No positive activity samples.');
cuts=unique(quantile(positive,[.25 .5 .75]));
cuts=cuts(cuts>min(positive) & cuts<max(positive));bounds=[0 cuts(:).' Inf];
ids=zeros(size(rho));
for j=1:numel(bounds)-1,ids(rho>bounds(j) & rho<=bounds(j+1))=j;end
number_of_bins=numel(bounds); bin_labels=cell(1,number_of_bins);bin_labels{1}='Zero';
for j=2:number_of_bins,bin_labels{j}=sprintf('Pos. %d',j-1);end
values=[data(:,5:10) data(:,15:16)];
metric_names={'active_L1','active_L2','active_L3','mean_spikes_L1','mean_spikes_L2','mean_spikes_L3', ...
    'torque_error_mNm','target_norm_mNm'};
median_values=NaN(number_of_bins,8);low=median_values;high=median_values;
rows=struct([]);counts=struct([]);r=0;
for j=1:number_of_bins
    mask=ids==j-1; n=sum(mask);
    counts(j).Bin=string(bin_labels{j});counts(j).Samples=n;counts(j).Episodes=numel(unique(data(mask,1)));
    if j==1,lower=0;upper=0;else,lower=bounds(j-1);upper=bounds(j);end
    counts(j).LowerExclusive=lower;counts(j).UpperInclusive=upper;
    for k=1:8
        x=values(mask,k);r=r+1;rows(r).Bin=string(bin_labels{j});rows(r).Metric=string(metric_names{k});rows(r).Samples=n;
        if isempty(x),q=[NaN NaN NaN];av=NaN;sd=NaN;else,q=quantile(x,[.25 .5 .75]);av=mean(x);sd=std(x,0);end
        rows(r).Q25=q(1);rows(r).Median=q(2);rows(r).Q75=q(3);rows(r).Mean=av;rows(r).StandardDeviation=sd;
        median_values(j,k)=q(2);low(j,k)=q(1);high(j,k)=q(3);
    end
end
counts=struct2table(counts);writetable(counts,fullfile(out,['activity_bin_counts' suffix '.csv']));
writetable(struct2table(rows),fullfile(out,['activity_grouped_statistics' suffix '.csv']));
save(fullfile(out,['activity_groups' suffix '.mat']),'bounds','bin_labels','median_values','low','high','counts','number_of_episodes');
[fig,tl,ax]=thesis_figure(4,1,'Final neural response grouped by event activity',s,visible);
handles=gobjects(1,5);x=(1:number_of_bins).';
for j=1:3
    offset=(j-2)*.12;
    handles(j)=errorbar(ax(1),x+offset,median_values(:,j),median_values(:,j)-low(:,j), ...
        high(:,j)-median_values(:,j),styles{j},'Marker','o','Color',layer_colors(j,:),'LineWidth',s.line_width);
    k=j+3;
    errorbar(ax(2),x+offset,median_values(:,k),median_values(:,k)-low(:,k),high(:,k)-median_values(:,k), ...
        styles{j},'Marker','o','Color',layer_colors(j,:),'LineWidth',s.line_width);
end
for k=7:8
    colors=[s.colors.error;s.colors.disturbance];j=k-6;
    errorbar(ax(3),x+(j-1.5)*.12,median_values(:,k),median_values(:,k)-low(:,k), ...
        high(:,k)-median_values(:,k),styles{j},'Marker','o','Color',colors(j,:),'LineWidth',s.line_width);
    handles(3+j)=plot(ax(1),NaN,NaN,styles{j},'Marker','o','Color',colors(j,:),'LineWidth',s.line_width);
end
bar(ax(4),x,counts.Samples,'FaceColor',s.colors.PD,'EdgeColor','none');
for j=1:number_of_bins
    text(ax(4),x(j),counts.Samples(j),sprintf('%d ep.',counts.Episodes(j)), ...
        'HorizontalAlignment','center','VerticalAlignment','bottom','Interpreter',s.interpreter,'FontSize',s.tick_font);
end
ylim(ax(4),[0 max(1,1.22*max(counts.Samples))]);
for j=1:4
    xlim(ax(j),[.5 number_of_bins+.5]);ax(j).XTick=x;
    if j<4,ax(j).XTickLabel=[];else,ax(j).XTickLabel=bin_labels;end
end
ylabel(ax(1),'$a_\ell$','FontSize',s.label_font);ylabel(ax(2),'$f_\ell$','FontSize',s.label_font);
upper_activity=high(:,1:6);upper_activity=upper_activity(isfinite(upper_activity));
activity_limit=max(.01,min(1,1.1*max(upper_activity)));
ylim(ax(1),[0 activity_limit]);ylim(ax(2),[0 activity_limit]);
upper_torque=high(:,7:8);upper_torque=upper_torque(isfinite(upper_torque));
ylim(ax(3),[0 max(.01,1.15*max(upper_torque))]);
ylabel(ax(3),'Torque $[\mathrm{mN\,m}]$','FontSize',s.label_font);
ylabel(ax(4),'Samples','FontSize',s.label_font);xlabel(ax(4),'Input activity interval','FontSize',s.label_font);
lg=legend(ax(1),handles,{'$L_1$','$L_2$','$L_3$','Error','Target'},'NumColumns',3,'Orientation','horizontal','Box','off', ...
    'Interpreter',s.interpreter,'FontSize',s.legend_font);lg.Layout.Tile='north';
if provisional
    lg.Title.String=sprintf('Provisional: %d/100 episodes',number_of_episodes);
    lg.Title.Interpreter=s.interpreter;lg.Title.FontSize=s.legend_font;
end
thesis_export_figure(fig,tl,fullfile(figout,['ActivityGroupedResults' suffix]),s);
end
