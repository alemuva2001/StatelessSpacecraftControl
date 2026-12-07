function info = plot_dvs_thesis_results(episode,visible)
%PLOT_DVS_THESIS_RESULTS DVS/V2E counts and the proposed model's 3D activity.
% addpath('Generated/Graficas_Draft'); plot_dvs_thesis_results(1,'off');
% Uses saved Data_DVS maps; no simulations, interpolation or smoothing.
% Default example is the first saved episode, not selected by agreement.
if nargin<1, episode=1; end
if nargin<2, visible='on'; end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
files=dir(fullfile(root,'Data_DVS','**',sprintf('ep_%04d_dvs.mat',episode)));
assert(numel(files)==1,'Expected exactly one DVS file for episode %d.',episode);
source=fullfile(files(1).folder,files(1).name);
m=matfile(source); rawtime=double(m.event_time); rawtime=rawtime(:);
N=numel(rawtime); sz=size(m,'events_on');
assert(isequal(sz,[256 256 N]) && isequal(size(m,'events_off'),sz));
assert(isequal(size(m,'events_v2e'),[256 256 2 N]));
assert(all(isfinite(rawtime)) && all(diff(rawtime)>0));
loaded=load(source,'meta'); meta=loaded.meta;
assert(meta.parameters.V2E && meta.completed_horizon);
dt=double(meta.parameters.dt);
assert(max(abs(diff(rawtime)-dt))<1e-9);
% Exclude the same initialization sample from both models and polarities.
keep=(2:N).'; t=rawtime(keep); own=zeros(N-1,2); reference=own;
point_parts=cell(ceil((N-1)/64),2); part=0;
for first=2:64:N
    ii=first:min(first+63,N); part=part+1;
    a=m.events_on(:,:,ii); b=m.events_off(:,:,ii);
    c=m.events_v2e(:,:,:,ii);
    for p=1:2
        if p==1, data=a>0; else, data=b>0; end
        ref=reshape(c(:,:,p,:),256,256,numel(ii))>0;
        own(ii-1,p)=sum(reshape(data,[],numel(ii)),1).';
        reference(ii-1,p)=sum(reshape(ref,[],numel(ii)),1).';
        [v,u,k]=ind2sub(size(data),find(data));
        stamp=rawtime(ii(k));
        point_parts{part,p}=[stamp(:) double(u(:)) double(v(:))];
    end
end
on=vertcat(point_parts{:,1}); off=vertcat(point_parts{:,2});
p=meta.parameters; pt=double(p.p_time(:)); active=any(p.p_val~=0,1).';
starts=pt(active & ~[false;active(1:end-1)]);
starts=starts(starts>=t(1) & starts<=t(end));
s=thesis_plot_style;
folder=fullfile(root,'Generated','Thesis_Draft_Figures');
out=fullfile(root,'Generated','outputs','dvs_thesis_figures');
if ~isfolder(out), mkdir(out); end

% Time series: counts of active pixels, not event multiplicities.
[fig,tl,ax]=thesis_figure(2,1,sprintf('DVS versus V2E - episode %d',episode),s,visible);
fig.Position(4)=11.2;
labels={'ON','OFF'};
limit=max([own(:);reference(:)])*1.06;
for j=1:2
    ha=plot(ax(j),t,own(:,j),s.lines.true,'Color',s.colors.true,'LineWidth',s.line_width);
    hb=plot(ax(j),t,reference(:,j),s.lines.estimated,'Color',s.colors.estimated,'LineWidth',s.line_width);
    for tt=starts.'
        xline(ax(j),tt,s.lines.disturbance,'Color',s.colors.disturbance, ...
            'LineWidth',s.marker_width,'HandleVisibility','off');
    end
    title(ax(j),sprintf('\\textbf{%s activity}',labels{j}),'FontSize',s.label_font);
    ylabel(ax(j),'Active pixels','FontSize',s.label_font);
    xlim(ax(j),[0 rawtime(end)]);ylim(ax(j),[0 max(1,limit)]);
    ax(j).XTick=0:20:rawtime(end);
    if j==1
        handles=[ha hb plot(ax(j),NaN,NaN,s.lines.disturbance, ...
            'Color',s.colors.disturbance,'LineWidth',s.marker_width)];
        ax(j).XTickLabel=[];
    end
end
linkaxes(ax,'x');xlabel(ax(2),'Time $[\mathrm{s}]$','FontSize',s.label_font);
lg=legend(ax(1),handles,{'Proposed model','V2E','Disturbance onset'}, ...
    'Orientation','horizontal','Box','off','Interpreter',s.interpreter,'FontSize',s.legend_font);
lg.Layout.Tile='north';
thesis_export_figure(fig,tl,fullfile(folder,'DVS_Comparison'),s);

% Each plotted point is one saved active pixel/polarity/time bin.
% No thinning or reconstruction of asynchronous event multiplicity.
plot_dvs_spacetime(on,off,rawtime(end),episode,visible);

info=struct('episode',episode,'source',source,'selection_rule', ...
    'Default episode 1 is the first saved episode, not chosen for agreement.', ...
    'dt_s',dt,'included_samples',numel(t),'excluded_samples',1, ...
    'initialization','First sample excluded from both models and both polarities.', ...
    'count_definition','Number of occupied pixels (>0) per polarity and saved time bin.', ...
    'cloud_definition','Every occupied pixel in the proposed model; no thinning or interpolation.', ...
    'cloud_axes','Time in seconds, u=column in pixels, v=row in pixels (v increases downward).', ...
    'cloud_polarity_colors','ON blue [0 0 1]; OFF red [1 0 0].', ...
    'cloud_view_azimuth_elevation_deg',[-40 28], ...
    'cloud_plot_box_aspect_ratio',[3.8 1 1], ...
    'cloud_time_direction','Increasing time towards screen right.', ...
    'ON_points',size(on,1),'OFF_points',size(off,1),'style_profile',s.profile, ...
    'figure_width_cm',s.width_cm,'disturbance_onsets_s',starts);
save(fullfile(out,sprintf('episode_%04d_plot_data.mat',episode)),'t','own','reference','on','off','info');
writetable(array2table([t own reference],'VariableNames', ...
    {'time_s','model_ON_active','model_OFF_active','V2E_ON_active','V2E_OFF_active'}), ...
    fullfile(out,sprintf('episode_%04d_active_pixel_counts.csv',episode)));
fid=fopen(fullfile(out,sprintf('episode_%04d_manifest.json',episode)),'w');
assert(fid>=0);cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(info,PrettyPrint=true));
disp(info);
end
