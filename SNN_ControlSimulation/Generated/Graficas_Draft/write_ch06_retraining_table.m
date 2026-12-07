function write_ch06_retraining_table(results)
%WRITE_CH06_RETRAINING_TABLE Full nominal comparison; recovery time at 0.5 deg.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(root,'Simulation'));
out=fullfile(root,'Generated','outputs','chapter06');
s=results.summary;episodes=results.per_episode;
assert(strcmp(results.status,'complete') && height(episodes)==300);
fid=fopen(fullfile(out,'table_RetrainingPerformance.tex'),'w');cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'\\begin{table}[H]\n\\centering\n\\caption{Closed-loop performance before and after the additional training stage, compared with the conventional PD controller.}\n');
fprintf(fid,'\\label{tab:RetrainingPerformance}\n\\small\n\\setlength{\\tabcolsep}{4pt}\n');
fprintf(fid,'\\begin{tabular}{@{}llccc@{}}\n\\toprule\n\\textbf{Metric} & \\textbf{Controller} & \\textbf{Mean} & \\textbf{Standard Deviation} & \\textbf{Maximum} \\\\\n\\midrule\n');
labels={'Maximum pointing error [$^\circ$]','Recovery time [$\mathrm{s}$]', ...
    'Residual pointing error [$^\circ$]','Maximum torque norm [$\mathrm{mN\,m}$]', ...
    'Quadratic control effort [$(\mathrm{N\,m})^2\mathrm{s}$]'};
names={'PD','Initial network','Retrained network'};
for k=1:5
    for c=1:3
        row=3*(k-1)+c;label='';if c==1,label=labels{k};end
        v=[s.Mean(row),s.StandardDeviation(row),s.Maximum(row)];text=cell(1,3);
        for j=1:3
            if ~isfinite(v(j)),text{j}='---';
            elseif k==5 && v(j)~=0,e=floor(log10(v(j)));text{j}=sprintf('$%.3f\\times10^{%d}$',v(j)/10^e,e);
            else,text{j}=sprintf('$%.3f$',v(j));end
        end
        fprintf(fid,'%s & %s & %s & %s & %s \\\\\n',label,names{c},text{:});
    end
    if k<5,fprintf(fid,'\\addlinespace\n');end
end
fprintf(fid,'\\bottomrule\n\\end{tabular}\n\\end{table}\n\n');
fprintf(fid,'Recovery below $0.5^\\circ$: PD $%d/100$, initial network $%d/100$, retrained network $%d/100$.\n', ...
    sum(episodes.Recovered(episodes.Controller=="PD")),sum(episodes.Recovered(episodes.Controller=="Initial")), ...
    sum(episodes.Recovered(episodes.Controller=="Final")));
fprintf(fid,'Recovery-time statistics use only episodes meeting the $0.5^\\circ$ criterion, with at least $2\\,\\mathrm{s}$ of observation and permanence until the simulation end. Other metrics include all 100 scenarios.\n');

end
