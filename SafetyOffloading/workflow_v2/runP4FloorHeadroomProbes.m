function results=runP4FloorHeadroomProbes(weights,runName,block,varargin)
%RUNP4FLOORHEADROOMPROBES Greedy eval on headroom/climb seeds.
% Optional Name-Value:
%   'seeds'  numeric row/vector (default [1301 1303] for legacy floor)
arguments
    weights (1,1) string
    runName (1,1) string
    block (1,1) double {mustBeInteger,mustBeNonnegative}
end
arguments (Repeating)
    varargin
end
seeds=[1301 1303];
allowReject=false;
for i=1:2:numel(varargin)
    switch string(varargin{i})
        case "seeds"
            seeds=double(varargin{i+1}(:)');
        case "fresh_allow_reject_triage"
            allowReject=logical(varargin{i+1});
    end
end
root=fileparts(mfilename('fullpath'));
out=fullfile(root,'outputs',runName,'floor',sprintf('block%02d',block));
if ~isfolder(out), mkdir(out); end
cfg=fullfile(root,'config','p3_bc_selected.json');
rows=struct('seed',{},'tu',{},'n_remote',{},'n_success',{});
for i=1:numel(seeds)
    seed=seeds(i);
    summary=runR3PilotCase(fullfile(out,sprintf('seed%d',seed)), ...
        'workflow_fresh_ddqn',seed,'config',cfg,'cpu_offered_load',0.85, ...
        'fresh_ddqn_epsilon',0,'fresh_exploration_mode','none', ...
        'fresh_coverage_rate',0,'fresh_weights_json',weights, ...
        'fresh_allow_reject_triage',allowReject);
    rows(end+1)=struct('seed',seed,'tu',double(summary.total_value), ...
        'n_remote',double(summary.n_remote_stages_done), ...
        'n_success',double(summary.n_success)); %#ok<AGROW>
end
tu=[rows.tu]; rem=[rows.n_remote];
results=struct('block',block,'seeds',seeds,'results',rows, ...
    'mean_tu',mean(tu),'mean_remote',mean(rem), ...
    'weights',char(weights), ...
    'generated_utc',char(datetime('now','TimeZone','UTC', ...
    'Format','yyyy-MM-dd''T''HH:mm:ss''Z''')));
fid=fopen(fullfile(out,'floor_results.json'),'w');
fprintf(fid,'%s',jsonencode(results,'PrettyPrint',true)); fclose(fid);
end
