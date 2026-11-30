function summary=runP4Online80Episode(rolloutId,weightsJson,runName,seedBase,varargin)
%RUNP4ONLINE80EPISODE One frozen-protocol physical online-training rollout.
% Optional Name-Value:
%   'explore_profile'  "anneal_coverage" (default) | "light_epsilon" | "greedy"
%   'epsilon'          override
%   'coverage_rate'    override
%   'exploration_mode' override ("coverage"|"none")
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
for i=1:2:numel(varargin)
    switch string(varargin{i})
        case "explore_profile", profile=string(varargin{i+1});
        case "epsilon", epsOverride=double(varargin{i+1});
        case "coverage_rate", covOverride=double(varargin{i+1});
        case "exploration_mode", modeOverride=string(varargin{i+1});
    end
end
if profile=="greedy"
    % On-policy exploit only: no epsilon noise in training rollouts.
    epsilon=0; coverageRate=0; explorationMode="none";
elseif profile=="light_epsilon"
    % Floor-online from a strong init: mild noise only, no coverage scramble.
    epsilon=0.05; coverageRate=0; explorationMode="none";
elseif profile=="cpi_epsilon"
    % CPI plan: ε=0.1 on-policy explore, REJECT triage allowed.
    epsilon=0.10; coverageRate=0; explorationMode="none";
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
root=fileparts(mfilename('fullpath'));
caseRoot=fullfile(root,'outputs',runName,'rollouts',sprintf('rollout%03d',rolloutId));
allowReject=profile=="cpi_epsilon";
summary=runR3PilotCase(caseRoot,'workflow_fresh_ddqn',seedBase+rolloutId, ...
    'config',fullfile(root,'config','p3_bc_selected.json'),'cpu_offered_load',0.85, ...
    'fresh_ddqn_epsilon',epsilon,'fresh_exploration_mode',explorationMode, ...
    'fresh_coverage_rate',coverageRate,'fresh_weights_json',weightsJson, ...
    'fresh_allow_reject_triage',allowReject);
end
