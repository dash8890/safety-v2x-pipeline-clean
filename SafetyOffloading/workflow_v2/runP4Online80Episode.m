function summary=runP4Online80Episode(rolloutId,weightsJson,runName,seedBase,varargin)
%RUNP4ONLINE80EPISODE One frozen-protocol physical online-training rollout.
% Optional Name-Value:
%   'explore_profile'  "anneal_coverage" (default) | "light_epsilon" | "greedy"
%                      | "cpi_epsilon" | "single_dev" | "multi_dev" | "light_eps_climb"
%   'epsilon'          override
%   'coverage_rate'    override
%   'exploration_mode' override ("coverage"|"none"|"single_dev"|"multi_dev")
%   'single_dev_max'   override max deviations per episode
arguments
    rolloutId (1,1) double {mustBeInteger,mustBePositive,mustBeLessThanOrEqual(rolloutId,88)}
    weightsJson (1,1) string
    runName (1,1) string = "p4_online80_dueling_run01"
    seedBase (1,1) double = 3000
end
arguments (Repeating)
    varargin
end
profile="anneal_coverage";
epsOverride=NaN; covOverride=NaN; modeOverride="";
devMaxOverride=NaN;
for i=1:2:numel(varargin)
    switch string(varargin{i})
        case "explore_profile", profile=string(varargin{i+1});
        case "epsilon", epsOverride=double(varargin{i+1});
        case "coverage_rate", covOverride=double(varargin{i+1});
        case "exploration_mode", modeOverride=string(varargin{i+1});
        case "single_dev_max", devMaxOverride=double(varargin{i+1});
    end
end
singleDevMax=0;
if profile=="greedy"
    epsilon=0; coverageRate=0; explorationMode="none";
elseif profile=="light_epsilon" || profile=="light_eps_climb"
    epsilon=0.05; coverageRate=0; explorationMode="none";
elseif profile=="cpi_epsilon"
    epsilon=0.10; coverageRate=0; explorationMode="none";
elseif profile=="single_dev"
    epsilon=0; coverageRate=0; explorationMode="single_dev"; singleDevMax=1;
elseif profile=="multi_dev"
    epsilon=0; coverageRate=0; explorationMode="multi_dev"; singleDevMax=3;
else
    annealEnd = 60;
    t = min(1.0, (rolloutId - 1) / (annealEnd - 1));
    coverageRate = 0.55 * (1 - t);
    epsilon      = 0.15 - 0.10 * t;   % 0.15 -> 0.05
    explorationMode="coverage";
end
if ~isnan(epsOverride), epsilon=epsOverride; end
if ~isnan(covOverride), coverageRate=covOverride; end
if strlength(modeOverride)>0, explorationMode=modeOverride; end
if ~isnan(devMaxOverride), singleDevMax=devMaxOverride; end
root=fileparts(mfilename('fullpath'));
caseRoot=fullfile(root,'outputs',runName,'rollouts',sprintf('rollout%03d',rolloutId));
allowReject=profile=="cpi_epsilon";
summary=runR3PilotCase(caseRoot,'workflow_fresh_ddqn',seedBase+rolloutId, ...
    'config',fullfile(root,'config','p3_bc_selected.json'),'cpu_offered_load',0.85, ...
    'fresh_ddqn_epsilon',epsilon,'fresh_exploration_mode',explorationMode, ...
    'fresh_coverage_rate',coverageRate,'fresh_weights_json',weightsJson, ...
    'fresh_allow_reject_triage',allowReject,'fresh_single_dev_max',singleDevMax);
end
