function thesis_export_figure(fig,layout,basename,style)
%THESIS_EXPORT_FIGURE Export the complete figure at its intended physical size.
if nargin<4 || isempty(style), style=thesis_plot_style; end
folder=fileparts(basename);
if ~isempty(folder) && ~isfolder(folder), mkdir(folder); end
drawnow;
assert(isequal(ancestor(layout,'figure'),fig),'Layout and figure do not match.');
% Explicit paper geometry avoids platform-dependent exportgraphics crop/scaling.
set(fig,'PaperUnits','centimeters','PaperPositionMode','manual');
original_units=fig.Units;
fig.Units='centimeters';
dimensions=fig.Position(3:4);
fig.Units=original_units;
set(fig,'PaperPosition',[0 0 dimensions],'PaperSize',dimensions,'InvertHardcopy','off');
print(fig,[basename '.pdf'],'-dpdf','-painters');
print(fig,[basename '.png'],'-dpng',sprintf('-r%d',style.png_dpi));
savefig(fig,[basename '.fig']);
end
