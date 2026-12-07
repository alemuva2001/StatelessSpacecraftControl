function configure_v2e_validation(model_file, enabled)
%CONFIGURE_V2E_VALIDATION Toggle the V2E branch in the loaded model only.
% The caller supplies V2E and dt in the simulation workspace. No save_system
% is performed, so Model.slx and unrelated open-model edits are preserved.
validateattributes(enabled,{'numeric','logical'},{'scalar','binary'});
load_system(model_file);
[~,model]=fileparts(model_file);
assert(strcmp(get_param(model,'SimulationStatus'),'stopped'), ...
    'Stop the model before changing its V2E configuration.');

callback=get_param(model,'InitFcn');
legacy=sprintf(['py.importlib.reload(py.importlib.import_module(''frame2events''));\n' ...
    'py.frame2events.reset();']);
marker='% V2E validation enabled explicitly by the simulation script.';
guarded=sprintf(['%s\n' ...
    'if exist(''V2E'',''var'') && V2E\n' ...
    '    initialize_v2e_validation(project_root,dt);\n' ...
    'end'],marker);
if ~contains(callback,marker)
    assert(contains(callback,legacy), ...
        'Unrecognized V2E initialization callback; model was not changed.');
    set_param(model,'InitFcn',strrep(callback,legacy,guarded));
else
    % Upgrade callbacks installed by an earlier call in this MATLAB session.
    old_guarded=sprintf(['%s\n' ...
        'if exist(''V2E'',''var'') && V2E\n' ...
        '    py.importlib.reload(py.importlib.import_module(''frame2events''));\n' ...
        '    py.frame2events.reset(dt);\n' ...
        'end'],marker);
    set_param(model,'InitFcn',strrep(callback,old_guarded,guarded));
end

commented='on';
if enabled, commented='off'; end
set_param([model '/V2E_Validation'],'Commented',commented);
% Do not log a constant placeholder output when the reference is disabled.
outputs=find_system(model,'SearchDepth',1,'IncludeCommented','on','BlockType','ToWorkspace');
for k=1:numel(outputs)
    if strcmp(get_param(outputs{k},'VariableName'),'Events_Matrix_Val')
        set_param(outputs{k},'Commented',commented);
    end
end
end
