function style = thesis_plot_style(profile)
%THESIS_PLOT_STYLE Single source of visual settings for thesis figures.
%   style = thesis_plot_style;          % Current thesis profile
%   style = thesis_plot_style('compact');
%   See THESIS_FIGURE_GUIDELINES.md. This function does not change groot.
if nargin<1, profile='standard'; end
style.profile=char(profile);
switch lower(char(profile))
    case 'standard'
        style.tick_font=14;
        style.label_font=16;
        style.legend_font=14;
    case 'compact'
        style.tick_font=11;
        style.label_font=12;
        style.legend_font=11;
    otherwise
        error('ThesisPlot:Profile','Unknown style profile: %s',profile);
end
style.width_cm=17;
style.panel_height_cm=4.2;
style.line_width=1.5;
style.axes_width=0.7;
style.marker_width=0.8;
style.grid_alpha=0.15;
style.png_dpi=600;
style.interpreter='latex';
style.colors.true=[0 0.4470 0.7410];
style.colors.estimated=[0.8500 0.3250 0.0980];
style.colors.PD=style.colors.true;
style.colors.NeuralD=style.colors.estimated;
style.colors.retrained=[0.4660 0.6740 0.1880];
style.colors.disturbance=[0.45 0.45 0.45];
style.colors.failure=[0.6350 0.0780 0.1840];
style.colors.error=[0.4940 0.1840 0.5560];
% Layers are not associated with individual body torque axes.
style.colors.layers=[0.30 0.08 0.45;0.52 0.28 0.66;0.72 0.53 0.82];
style.colors.torque_components=[style.colors.true;style.colors.estimated;style.colors.retrained];
style.colors.components=[style.colors.true; style.colors.estimated; ...
    0.9290 0.6940 0.1250; 0.4940 0.1840 0.5560];
style.lines.true='-';
style.lines.estimated='--';
style.lines.disturbance=':';
end
