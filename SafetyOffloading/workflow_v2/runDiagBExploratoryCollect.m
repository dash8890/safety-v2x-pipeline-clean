function summaries=runDiagBExploratoryCollect(outputDir,weights,seeds,varargin)
%RUNDIAGBEXPLORATORYCOLLECT Diagnostic B: exploratory rollouts from valid BC.
% Uses epsilon + coverage-directed helper/action noise while keeping BC greedy
% as the base policy. Remote commit remains legal (scores not masked).
arguments
    outputDir (1,1) string
    weights (1,1) string
    seeds (1,:) double {mustBeInteger,mustBePositive}
end
arguments (Repeating)
    varargin
end
eps=0.15; coverage=0.55; cfg="";
for i=1:2:numel(varargin)
    switch string(varargin{i})
        case "epsilon", eps=double(varargin{i+1});
        case "coverage_rate", coverage=double(varargin{i+1});
        case "config", cfg=string(varargin{i+1});
    end
end
root=fileparts(mfilename('fullpath'));
if strlength(cfg)==0, cfg=fullfile(root,'config','p3_bc_selected.json'); end
if ~isfile(weights), error('BC weights not found: %s',weights); end
if ~isfolder(outputDir), mkdir(outputDir); end

summaries=struct('seed',{},'tu',{},'n_remote',{},'n_success',{});
for i=1:numel(seeds)
    seed=seeds(i);
    caseRoot=fullfile(outputDir,sprintf('seed%d',seed));
    summary=runR3PilotCase(caseRoot,'workflow_fresh_bc',seed, ...
        'config',cfg,'cpu_offered_load',0.85, ...
        'fresh_ddqn_epsilon',eps,'fresh_exploration_mode','coverage', ...
        'fresh_coverage_rate',coverage,'fresh_weights_json',weights);
    summaries(end+1)=struct('seed',seed,'tu',double(summary.total_value), ...
        'n_remote',double(summary.n_remote_stages_done), ...
        'n_success',double(summary.n_success)); %#ok<AGROW>
    fprintf('diagB collect seed %d TU=%g remote=%g\n',seed, ...
        summaries(end).tu,summaries(end).n_remote);
end
manifest=struct('label','diag_b_exploratory','weights',char(weights), ...
    'seeds',seeds,'epsilon',eps,'coverage_rate',coverage, ...
    'results',summaries,'generated_utc',char(datetime('now','TimeZone','UTC', ...
    'Format','yyyy-MM-dd''T''HH:mm:ss''Z''')));
fid=fopen(fullfile(outputDir,'collect_manifest.json'),'w');
fprintf(fid,'%s',jsonencode(manifest,'PrettyPrint',true)); fclose(fid);
end
