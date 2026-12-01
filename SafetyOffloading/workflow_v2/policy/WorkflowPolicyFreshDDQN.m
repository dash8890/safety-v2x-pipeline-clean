function [action,X,W]=WorkflowPolicyFreshDDQN(W)
%WORKFLOWPOLICYFRESHDDQN Candidate-index fresh-action policy entrypoint.
% Optional W.fresh_exploration_mode:
%   "none" / ""     — greedy (+ optional epsilon)
%   "coverage"      — coverage-directed explore
%   "single_dev"    — at most N alternative legal actions per episode
%   "multi_dev"     — same mechanism with higher budget
c=WorkflowCandidateBuilder(W); X=WorkflowFreshCandidateFeatures(W,c);
score=bcScore(W,X);
if isempty(score)
    score=2*X(:,8)-0.15*X(:,6)-0.10*X(:,9)+0.05*X(:,10);
end
score(categoricalKind(c,"STOP_PLAN"))=-1e6;
allowReject=isfield(W,'fresh_allow_reject_triage') && logical(W.fresh_allow_reject_triage);
if ~allowReject
    for i=1:numel(c)
        if c(i).kind~="REJECT_WORKFLOW", continue; end
        for j=1:numel(c)
            if c(j).kind=="COMMIT_LOCAL" && c(j).workflow_id==c(i).workflow_id
                score(i)=-1e6; break
            end
        end
    end
end
legalMask=score>-1e5;
legal=find(legalMask);
eps=0; if isfield(W,'fresh_ddqn_epsilon'), eps=double(W.fresh_ddqn_epsilon); end
coverageRate=0;
if isfield(W,'fresh_coverage_rate'), coverageRate=double(W.fresh_coverage_rate); end
mode="none";
if isfield(W,'fresh_exploration_mode'), mode=string(W.fresh_exploration_mode); end
if ~isfield(W,'fresh_single_dev_used'), W.fresh_single_dev_used=0; end
if ~isfield(W,'fresh_single_dev_max'), W.fresh_single_dev_max=0; end
devBudget=double(W.fresh_single_dev_max);
if mode=="single_dev" && devBudget<=0, devBudget=1; end
if mode=="multi_dev" && devBudget<=0, devBudget=3; end

[~,greedyIx]=max(score);
didDev=false;
if (mode=="single_dev" || mode=="multi_dev") && W.fresh_single_dev_used<devBudget && numel(legal)>1
    legalScores=score(legal);
    [~,ord]=sort(legalScores,'descend');
    top=legal(ord(1:min(3,numel(ord))));
    alts=top(top~=greedyIx);
    if isempty(alts)
        alts=legal(legal~=greedyIx);
    end
    if ~isempty(alts)
        margins=abs(score(alts)-score(greedyIx));
        [~,mIx]=min(margins);
        ix=alts(mIx);
        action=c(ix); action.detail="fresh_ddqn_single_dev";
        W.fresh_single_dev_used=W.fresh_single_dev_used+1;
        didDev=true;
    end
end
if ~didDev
    coverageMode=mode=="coverage";
    if coverageMode && coverageRate>0 && numel(legal)>1 && rand()<coverageRate
        ix=coveragePick(W,c,X,legal); action=c(ix); action.detail="fresh_ddqn_coverage";
    elseif eps>0 && numel(legal)>1 && rand()<eps
        ix=legal(randi(numel(legal))); action=c(ix); action.detail="fresh_ddqn_explore";
    else
        ix=greedyIx; action=c(ix); action.detail="fresh_ddqn_greedy";
    end
end
W.fresh_last_legal_mask=legalMask;
end

function ix=coveragePick(W,c,X,legal)
counts=zeros(1,800);
if isfield(W,'fresh_coverage_counts') && ~isempty(W.fresh_coverage_counts)
    counts(1:min(numel(counts),numel(W.fresh_coverage_counts)))=W.fresh_coverage_counts(1:min(numel(counts),numel(W.fresh_coverage_counts)));
end
bins=zeros(size(legal));
for i=1:numel(legal), bins(i)=WorkflowFreshCoverageBin(c(legal(i)),X(legal(i),:)); end
w=1./(1+counts(bins)); w=w/sum(w); ix=legal(find(rand()<=cumsum(w),1));
end

function score=bcScore(W,X)
score=[];
wfield='fresh_weights_json'; if ~isfield(W,wfield), wfield='fresh_bc_weights_json'; end
if ~isfield(W,wfield) || ~isfile(W.(wfield)), return; end
persistent cachePath cache
if isempty(cache) || ~strcmp(char(cachePath),char(W.(wfield)))
    d=jsondecode(fileread(W.(wfield))); s=d.state_dict;
    if isfield(d,'architecture') && string(d.architecture)=="dueling_ddqn"
        cache=struct('dueling',true, ...
            'ew',double(s.encoder_0_weight),'eb',double(s.encoder_0_bias(:))', ...
            'vw1',double(s.value_0_weight),'vb1',double(s.value_0_bias(:))', ...
            'vw2',double(s.value_2_weight),'vb2',double(s.value_2_bias), ...
            'aw1',double(s.advantage_0_weight),'ab1',double(s.advantage_0_bias(:))', ...
            'aw2',double(s.advantage_2_weight),'ab2',double(s.advantage_2_bias));
    else
        cache=struct('dueling',false,'w1',double(s.net_0_weight),'b1',double(s.net_0_bias(:))', ...
            'w2',double(s.net_2_weight),'b2',double(s.net_2_bias));
    end
    cachePath=W.(wfield);
end
if cache.dueling
    din=size(cache.ew,2); Xuse=fitFeatDim(X,din);
    h=max(0,Xuse*cache.ew'+cache.eb);
    z=mean(h,1);
    vh=max(0,z*cache.vw1'+cache.vb1); v=vh*cache.vw2'+cache.vb2;
    ah=max(0,[h repmat(z,size(h,1),1)]*cache.aw1'+cache.ab1);
    a=ah*cache.aw2'+cache.ab2;
    score=v+a-mean(a);
else
    din=size(cache.w1,2); Xuse=fitFeatDim(X,din);
    h=max(0,Xuse*cache.w1'+cache.b1);
    score=h*cache.w2'+cache.b2;
end
end

function Xuse=fitFeatDim(X,din)
d=size(X,2);
if d==din, Xuse=X; return; end
if d>din, Xuse=X(:,1:din); return; end
Xuse=[X zeros(size(X,1),din-d)];
end

function tf=categoricalKind(c,k)
tf=false(numel(c),1); for i=1:numel(c), tf(i)=c(i).kind==k; end
end
