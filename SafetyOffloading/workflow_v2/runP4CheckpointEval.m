function runP4CheckpointEval(weights, outputDir, seeds)
%RUNP4CHECKPOINTEVAL Evaluate any frozen checkpoint on fixed validation seeds.
arguments
    weights (1,1) string
    outputDir (1,1) string = ""
    seeds (1,:) double = [1301 1302]
end
root = fileparts(mfilename('fullpath'));
if ~isfile(weights)
    error('Checkpoint not found: %s', weights);
end
if strlength(outputDir) == 0
    [~,label] = fileparts(weights);
    outputDir = fullfile(root, 'outputs', "eval_" + label);
end
cfg = fullfile(root, 'config', 'p3_bc_selected.json');
for i = 1:numel(seeds)
    seedDir = fullfile(outputDir, sprintf('seed%d', seeds(i)));
    runR3PilotCase(seedDir, ...
        'workflow_fresh_ddqn', seeds(i), 'config', cfg, ...
        'cpu_offered_load', 0.85, ...
        'fresh_ddqn_epsilon', 0, ...
        'fresh_exploration_mode', 'none', ...
        'fresh_coverage_rate', 0, ...
        'fresh_weights_json', weights);
end
manifest = struct('weights', weights, 'seeds', seeds, ...
    'mode', 'greedy_fixed_validation', ...
    'cpu_offered_load', 0.85, ...
    'generated_utc', char(datetime('now', 'TimeZone', 'UTC', 'Format', 'yyyy-MM-dd''T''HH:mm:ss''Z''')));
fid = fopen(fullfile(outputDir, 'checkpoint_eval_manifest.json'), 'w');
fprintf(fid, '%s', jsonencode(manifest, 'PrettyPrint', true));
fclose(fid);
fprintf('Checkpoint eval complete: %s\n', outputDir);
end
