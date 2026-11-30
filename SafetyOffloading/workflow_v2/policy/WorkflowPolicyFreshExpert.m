function [action,X]=WorkflowPolicyFreshExpert(W)
%WORKFLOWPOLICYFRESHEXPERT Remote-capable teacher over WorkflowCandidateBuilder.
% Matches the successful multi-hop chain observed under Run17 B12:
%   stage A/C/D → COMMIT_LOCAL
%   stage B     → REQUEST_REMOTE_COMMIT (after hasCommitment gates eligibility)
% Never rejects an uncommitted workflow; DropLow-style value filters are
% unsafe under the P3 config where phased_values is off (all values = 1).
c=WorkflowCandidateBuilder(W);
X=WorkflowFreshCandidateFeatures(W,c);
if isempty(c)
    action=struct('kind',"STOP_PLAN",'workflow_id',0,'stage_id',"", ...
        'helper_id',0,'edge_id',0,'detail',"expert_empty");
    return
end

stageIx=[];
for i=1:numel(c)
    if c(i).kind=="COMMIT_LOCAL" || c(i).kind=="REQUEST_REMOTE_COMMIT"
        stageIx(end+1)=i; %#ok<AGROW>
    end
end
if isempty(stageIx)
    action=pickReleaseOrStop(c);
    return
end

bestKey=inf; bestWf=0; bestStage="";
for k=1:numel(stageIx)
    i=stageIx(k);
    wf=wfOf(W,c(i).workflow_id);
    key=wf.absolute_deadline_s+1e-9*double(c(i).workflow_id);
    if key<bestKey
        bestKey=key;
        bestWf=c(i).workflow_id;
        bestStage=string(c(i).stage_id);
    end
end

if bestStage=="B"
    bestIx=0; bestCost=inf;
    for i=1:numel(c)
        if c(i).kind~="REQUEST_REMOTE_COMMIT", continue; end
        if c(i).workflow_id~=bestWf || string(c(i).stage_id)~=bestStage, continue; end
        cost=remoteCost(W,c(i),X,i);
        if cost<bestCost
            bestCost=cost; bestIx=i;
        end
    end
    if bestIx>0
        action=c(bestIx); action.detail="expert_remote_b";
        return
    end
end

for i=1:numel(c)
    if c(i).kind=="COMMIT_LOCAL" && c(i).workflow_id==bestWf && string(c(i).stage_id)==bestStage
        action=c(i); action.detail="expert_local";
        return
    end
end
action=pickReleaseOrStop(c);
end

function action=pickReleaseOrStop(c)
for i=1:numel(c)
    if c(i).kind=="RELEASE_EDGE"
        action=c(i); action.detail="expert_release";
        return
    end
end
for i=1:numel(c)
    if c(i).kind=="STOP_PLAN"
        action=c(i); action.detail="expert_stop";
        return
    end
end
action=c(1); action.detail="expert_fallback";
end

function cost=remoteCost(W,a,X,ix)
% Prefer lightly loaded, high-Hz helpers; fall back to helper index.
if ~isempty(X) && ix<=size(X,1)
    load=X(ix,9); hz=max(X(ix,10),1e-6);
    cost=load/hz+0.01*double(a.helper_id);
    return
end
cost=double(a.helper_id);
if a.helper_id>=1 && a.helper_id<=numel(W.cpu)
    q=0;
    S=W.cpu(a.helper_id);
    if ~isempty(S.running), q=q+S.running.remaining; end
    for j=1:numel(S.queue), q=q+S.queue(j).remaining; end
    cost=q/max(S.available_hz,1)+0.05;
end
end

function wf=wfOf(W,id)
wf=W.workflows(1);
for i=1:numel(W.workflows)
    if W.workflows(i).workflow_id==id, wf=W.workflows(i); return; end
end
end
