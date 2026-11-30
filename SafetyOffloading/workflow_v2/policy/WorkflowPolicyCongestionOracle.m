function [action,X]=WorkflowPolicyCongestionOracle(W)
%WORKFLOWPOLICYCONGESTIONORACLE Diagnostic-A hand rule with congestion signals.
% Keeps the expert multi-hop skeleton (A/C/D local, B remote) but replaces
% earliest-deadline selection with feasibility scoring under edge load:
%   n_active, episode_frac, predicted_origin_wait, remaining_stages.
% Schema stays 16-D (X from WorkflowFreshCandidateFeatures) so Run22 is safe.
c=WorkflowCandidateBuilder(W);
X=WorkflowFreshCandidateFeatures(W,c);
if isempty(c)
    action=struct('kind',"STOP_PLAN",'workflow_id',0,'stage_id',"", ...
        'helper_id',0,'edge_id',0,'detail',"oracle_empty");
    return
end

sig=congestionSignals(W);
stageIx=commitIndices(c);
if isempty(stageIx)
    action=triageOrRelease(W,c,sig);
    return
end

bestScore=-inf; bestWf=0; bestStage=""; bestFeas=-inf;
for k=1:numel(stageIx)
    i=stageIx(k);
    wf=wfOf(W,c(i).workflow_id);
    rem=remainingStages(W,c(i).workflow_id);
    slack=wf.absolute_deadline_s-W.now_s;
    pred=predictCompletionS(W,c(i),sig,rem);
    feas=slack-pred;
    % Prefer feasible workflows; among them, earliest deadline as tie-break.
    score=feas*1000-wf.absolute_deadline_s;
    if score>bestScore
        bestScore=score; bestWf=c(i).workflow_id; bestStage=string(c(i).stage_id);
        bestFeas=feas;
    end
end

% Reject triage disabled for probe v2 (v1 hurt 1301/1302). Feasibility
% selection alone is the feature-information test.

if bestStage=="B"
    bestIx=0; bestCost=inf;
    for i=1:numel(c)
        if c(i).kind~="REQUEST_REMOTE_COMMIT", continue; end
        if c(i).workflow_id~=bestWf || string(c(i).stage_id)~=bestStage, continue; end
        cost=remoteCost(W,c(i),X,i,sig);
        if cost<bestCost
            bestCost=cost; bestIx=i;
        end
    end
    if bestIx>0
        action=c(bestIx);
        action.detail=sprintf('oracle_remote_b_feas=%.3f_nact=%d_ep=%.2f_ow=%.3f', ...
            bestFeas,sig.n_active,sig.episode_frac,sig.origin_wait_s);
        return
    end
end

for i=1:numel(c)
    if c(i).kind=="COMMIT_LOCAL" && c(i).workflow_id==bestWf && string(c(i).stage_id)==bestStage
        action=c(i);
        action.detail=sprintf('oracle_local_feas=%.3f_nact=%d_ep=%.2f_ow=%.3f', ...
            bestFeas,sig.n_active,sig.episode_frac,sig.origin_wait_s);
        return
    end
end
action=triageOrRelease(W,c,sig);
end

function action=triageOrRelease(W,c,sig)
rej=rejectDoomed(W,c,sig);
if ~isempty(rej), action=rej; return; end
for i=1:numel(c)
    if c(i).kind=="RELEASE_EDGE"
        action=c(i); action.detail="oracle_release"; return
    end
end
for i=1:numel(c)
    if c(i).kind=="STOP_PLAN"
        action=c(i); action.detail="oracle_stop"; return
    end
end
action=c(1); action.detail="oracle_fallback";
end

function action=rejectDoomed(W,c,sig)
action=[];
bestKey=inf; bestIx=0;
for i=1:numel(c)
    if c(i).kind~="REJECT_WORKFLOW", continue; end
    wf=wfOf(W,c(i).workflow_id);
    rem=remainingStages(W,c(i).workflow_id);
    slack=wf.absolute_deadline_s-W.now_s;
    pred=sig.origin_wait_s+0.18*rem+0.05*max(0,sig.n_active-6);
    feas=slack-pred;
    if feas>=0.05, continue; end
    key=feas; % most negative first
    if key<bestKey
        bestKey=key; bestIx=i;
    end
end
if bestIx>0
    action=c(bestIx);
    action.detail=sprintf('oracle_reject_feas=%.3f_nact=%d_ow=%.3f', ...
        bestKey,sig.n_active,sig.origin_wait_s);
end
end

function sig=congestionSignals(W)
sig=struct();
sig.n_active=0;
for i=1:numel(W.workflows)
    if W.workflows(i).status=="ACTIVE", sig.n_active=sig.n_active+1; end
end
dur=5.5;
if isfield(W,'cfg') && isfield(W.cfg,'experiment') && isfield(W.cfg.experiment,'duration_s')
    dur=double(W.cfg.experiment.duration_s);
end
sig.episode_frac=min(1,max(0,W.now_s/max(dur,1e-9)));
origin=W.cpu(W.origin_id);
q=queuedCycles(origin);
hz=max(origin.available_hz,1);
sig.origin_wait_s=q/hz;
sig.origin_load=min(2,q/(hz*max(W.rel_deadline_s,1e-9)));
end

function t=predictCompletionS(W,a,sig,rem)
% Feasibility-analysis-aligned rough model: under saturation the first local
% stage alone can cost 0.4–0.56s; early chains finish ~0.2s total.
stageCost=0.05;
if sig.origin_wait_s>0.12
    stageCost=0.12+0.35*min(1,sig.origin_wait_s/0.5);
elseif sig.n_active>=10
    stageCost=0.08;
end
link=0.04;
if string(a.stage_id)=="B"
    t=sig.origin_wait_s*0.25+helperWait(W,a.helper_id)+stageCost*rem+link*rem;
else
    t=sig.origin_wait_s+stageCost*rem+link*max(0,rem-1);
end
end

function w=helperWait(W,helper)
w=0.05;
if helper<=0, return; end
adv=latestAdv(W,helper);
if isempty(adv), return; end
w=(adv.queued_cycles+adv.admitted_pending_cycles)/max(adv.available_cpu_hz,1);
end

function cost=remoteCost(W,a,X,ix,sig)
if ~isempty(X) && ix<=size(X,1)
    load=X(ix,9); hz=max(X(ix,10),1e-6);
    cost=load/hz+0.01*double(a.helper_id)+0.02*sig.n_active*load;
    return
end
cost=double(a.helper_id)+helperWait(W,a.helper_id);
end

function ix=commitIndices(c)
ix=[];
for i=1:numel(c)
    if c(i).kind=="COMMIT_LOCAL" || c(i).kind=="REQUEST_REMOTE_COMMIT"
        ix(end+1)=i; %#ok<AGROW>
    end
end
end

function n=remainingStages(W,wfId)
n=0;
for i=1:numel(W.stages)
    s=W.stages(i);
    if s.workflow_id~=wfId, continue; end
    if s.status=="DONE" || s.status=="EXPIRED" || s.status=="CANCELLED", continue; end
    n=n+1;
end
if n==0, n=4; end
end

function q=queuedCycles(S)
q=0;
if ~isempty(S.running), q=q+S.running.remaining; end
for j=1:numel(S.queue), q=q+S.queue(j).remaining; end
end

function a=latestAdv(W,h)
a=[]; t=-inf;
if ~isfield(W,'advertisements'), return; end
for i=1:numel(W.advertisements)
    x=W.advertisements(i);
    if x.helper_id==h && W.now_s<=x.rx_s+x.ttl_s && x.rx_s>t
        a=x; t=x.rx_s;
    end
end
end

function wf=wfOf(W,id)
wf=W.workflows(1);
for i=1:numel(W.workflows)
    if W.workflows(i).workflow_id==id, wf=W.workflows(i); return; end
end
end
