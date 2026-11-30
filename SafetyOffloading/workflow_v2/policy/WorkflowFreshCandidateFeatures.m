function X=WorkflowFreshCandidateFeatures(W,candidates)
%WORKFLOWFRESHCANDIDATEFEATURES Causal features for fresh action candidates.
% Rows align exactly with WorkflowCandidateBuilder's executable action union.
% Dims 1-16: legacy causal features. Dims 17-22: congestion/feasibility (CPI plan).
n=numel(candidates); X=zeros(n,22);
originQ=queued(W.cpu(W.origin_id)); originHz=max(W.cpu(W.origin_id).available_hz,1);
n_data_frags=0;
if isfield(W,'log')
    for li=1:numel(W.log)
        e=W.log(li);
        if (e.type=="FRAGMENT_TX"||e.type=="FRAGMENT_RX") && ~contains(string(e.detail),"ctrl")
            n_data_frags=n_data_frags+1;
        end
    end
end
frag_rate=min(1,n_data_frags/200);
sig=congestionSignalsLocal(W);
deadline=max(W.rel_deadline_s,1e-9);
for i=1:n
    a=candidates(i); X(i,1:5)=double(a.kind==["COMMIT_LOCAL" "REQUEST_REMOTE_COMMIT" "RELEASE_EDGE" "REJECT_WORKFLOW" "STOP_PLAN"]);
    X(i,6)=min(2,originQ/(originHz*deadline));
    [cycles,slack]=stageState(W,a); X(i,7)=cycles/1e7; X(i,8)=max(-1,min(2,slack/deadline));
    if a.helper_id>0
        adv=latestAdv(W,a.helper_id);
        if ~isempty(adv)
            X(i,9)=min(2,(adv.queued_cycles+adv.admitted_pending_cycles)/max(adv.available_cpu_hz*W.rel_deadline_s,1));
            X(i,10)=adv.available_cpu_hz/max([W.cpu.available_hz]);
        end
    end
    X(i,11:14)=stageOneHot(a.stage_id);
    X(i,15)=a.helper_id/max(numel(W.cpu),1);
    X(i,16)=frag_rate;
    % Congestion / feasibility (oracle-aligned)
    X(i,17)=min(1,sig.n_active/30);
    X(i,18)=sig.episode_frac;
    X(i,19)=min(2,sig.origin_wait_s/deadline);
    X(i,20)=sig.origin_load;
    rem=remainingStagesLocal(W,a.workflow_id);
    X(i,21)=min(1,rem/4);
    pred=predictCompletionLocal(W,a,sig,rem);
    X(i,22)=max(-1,min(2,(slack-pred)/deadline));
end

function z=stageOneHot(stage)
z=zeros(1,4);
switch string(stage)
    case "A", z(1)=1; case "B", z(2)=1; case "C", z(3)=1; case "D", z(4)=1;
end
end
end

function sig=congestionSignalsLocal(W)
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
q=queued(origin);
hz=max(origin.available_hz,1);
sig.origin_wait_s=q/hz;
sig.origin_load=min(2,q/(hz*max(W.rel_deadline_s,1e-9)));
end

function n=remainingStagesLocal(W,wfId)
n=0;
if wfId<=0, n=4; return; end
for i=1:numel(W.stages)
    s=W.stages(i);
    if s.workflow_id~=wfId, continue; end
    if s.status=="DONE" || s.status=="EXPIRED" || s.status=="CANCELLED", continue; end
    n=n+1;
end
if n==0, n=4; end
end

function t=predictCompletionLocal(W,a,sig,rem)
stageCost=0.05;
if sig.origin_wait_s>0.12
    stageCost=0.12+0.35*min(1,sig.origin_wait_s/0.5);
elseif sig.n_active>=10
    stageCost=0.08;
end
link=0.04;
if string(a.stage_id)=="B"
    hw=0.05;
    if a.helper_id>0
        adv=latestAdv(W,a.helper_id);
        if ~isempty(adv)
            hw=(adv.queued_cycles+adv.admitted_pending_cycles)/max(adv.available_cpu_hz,1);
        end
    end
    t=sig.origin_wait_s*0.25+hw+stageCost*rem+link*rem;
else
    t=sig.origin_wait_s+stageCost*rem+link*max(0,rem-1);
end
end

function q=queued(S)
q=0; if ~isempty(S.running), q=q+S.running.remaining; end
for j=1:numel(S.queue), q=q+S.queue(j).remaining; end
end
function [cycles,slack]=stageState(W,a)
cycles=0; slack=0;
for i=1:numel(W.stages)
    s=W.stages(i); if s.workflow_id==a.workflow_id && s.stage_id==a.stage_id
        cycles=s.required_cycles; for j=1:numel(W.workflows), if W.workflows(j).workflow_id==a.workflow_id, slack=W.workflows(j).absolute_deadline_s-W.now_s; end, end; return
    end
end
end
function a=latestAdv(W,h)
a=[]; t=-inf; if ~isfield(W,'advertisements'), return; end
for i=1:numel(W.advertisements)
    x=W.advertisements(i); if x.helper_id==h && W.now_s<=x.rx_s+x.ttl_s && x.rx_s>t, a=x; t=x.rx_s; end
end
end
