import numpy as np
from ai2t.agents.cre_agent import CREAgent, Skill as CRESkill, SkillApplication
from ai2t.learning_mechs.when import VectorTransformMixin

from ai2t.utils import PrintElapse
from datetime import datetime


class LHSLearner(VectorTransformMixin):
    ''' Learns a direct mapping from states to the match (i.e. the
        selection and arguments) that a skill should be applied to.
    '''
    def __init__(self, skill, **kwargs):
        kwargs['one_hot'] = kwargs.get('one_hot', True)

        self.skill = skill
        self.agent = skill.agent

        VectorTransformMixin.__init__(self, skill, encode_relative=False, **kwargs)

        from sklearn.tree import DecisionTreeClassifier
        self.classifier = DecisionTreeClassifier()
        self.match_map = {}
        self.inv_match_map = {}

    def ifit(self, state, skill_app, reward):
        match_ids = tuple([m.id for m in skill_app.match])
        tup = (match_ids, reward)
        if(tup not in self.match_map):
            y = len(self.match_map)
            self.match_map[tup] = y
            self.inv_match_map[y] = tup
        y = self.match_map[tup]
        self.add_example(state, skill_app, y) # Insert into X_nom, Y
        self.classifier.fit(self.X_nom, self.Y) # Re-fit

    def remove(self, state, skill_app):
        self.remove_example(state, skill_app)
        if(len(self.examples) > 0):
            self.classifier.fit(self.X_nom, self.Y)

    def predict_match(self, state):
        if(len(self.examples) == 0):
            return None

        continuous, nominal = self.transform(state, None)
        n_feats = self.X_nom.shape[1]
        X = np.zeros((1, n_feats), dtype=np.int64)
        X[0, :min(n_feats, len(nominal))] = nominal[:n_feats]
        prediction = self.classifier.predict(X)[0]
        match_ids, reward = self.inv_match_map[prediction]

        if(reward > 0):
            wm = state.get("working_memory")
            return [wm.get_fact(id=_id) for _id in match_ids]
        return None

    def predict(self, state, match):
        ''' When-learner interface: 1.0 if 'match' is the predicted match. '''
        if(len(self.examples) == 0):
            return 0.0
        pred_match = self.predict_match(state)
        if(pred_match is None):
            return -1.0
        is_same = [m.id for m in pred_match] == [m.id for m in match]
        return 1.0 if is_same else -1.0


class Skill(CRESkill):
    ''' A CREAgent Skill which chooses its match with a single LHSLearner
        instead of with its where- and when-learning mechanisms.
    '''
    def __init__(self, agent, action_type, how_part, **kwargs):
        super().__init__(agent, action_type, how_part, **kwargs)
        self.lhs_learner = LHSLearner(self)

        # The LHSLearner also stands in for the when-learning mechanism
        self.when_lrn_mech = self.lhs_learner

    def get_applications(self, state, skip_when=False):
        match = self.lhs_learner.predict_match(state)
        if(match is not None):
            skill_app = SkillApplication(self, match, state, when_pred=1.0)
            return [skill_app] if skill_app is not None else []
        else:
            return []

# -----------------------
# : TwoMech


class TwoMech(CREAgent):
    skill_cls = Skill

    def __init__(self, **config):
        # Parent defines learning-mechanism classes and args + action_chooser
        super().__init__(**config)
        self.action_chooser = lambda s,sas : sas[0]
        self.prev_incorrect = False

# ------------------------------------------------
# : Act, Act_All
    def get_skill_applications(self, state, **kwargs):
        # Force to ask for hint if prev action was incorrect
        if(self.prev_incorrect):
            return []

        skill_apps = []
        for skill in self.skills.values():
            for skill_app in skill.get_applications(state):
                skill_apps.append(skill_app)
        skill_apps = self.action_filter(state, skill_apps, **self.action_filter_args)

        return skill_apps

# ------------------------------------------------
# : Train

    def best_skill_explanations(self, state, skill_apps, alpha=0.1):
        def get_score(skill_app):
            match = skill_app.skill.lhs_learner.predict_match(state)
            if(match is None):
                return -1
            return tuple([m.id for m in match]) == tuple([m.id for m in skill_app.match])

        scored_apps = [x for x in [(get_score(sa), sa) for sa in skill_apps]]# if x[0] > 0.0]
        if(len(scored_apps) > 0):
            srted = sorted(scored_apps, key=lambda x: -x[0])

            # Keep only explanations with scores within alpha% of the max.
            max_score = srted[0][0]
            thresh = max_score*(1-alpha)
            k = 1
            for k in range(1,len(srted)):
                if(srted[k][0] < thresh):
                    break

            return [x[1] for x in srted[:k]]
        else:
            return []

    def _remove_skill_app(self, skill_app, is_start=None, **kwargs):
        state = skill_app.state
        skill = skill_app.skill

        skill.lhs_learner.remove(state, skill_app)
        skill.which_lrn_mech.remove(state, skill_app)

        # If a skill has no supporting skill_apps then delete it
        if(skill_app.uid in skill.skill_apps):
            del skill.skill_apps[skill_app.uid]
            if(len(skill.skill_apps) == 0):
                self.remove_skill(skill)

    def _ifit_skill_app(self, skill_app, reward, is_start=None, **kwargs):
        if(reward is None):
            self._remove_skill_app(skill_app, is_start, **kwargs)
            return

        state = skill_app.state
        skill = skill_app.skill

        # Add skill_app to the skill's supporting skill_apps
        skill.skill_apps[skill_app.uid] = skill_app

        # Fit the skill's LHS learner (which replaces where and when)
        skill.lhs_learner.ifit(state, skill_app, reward)
        skill.which_lrn_mech.ifit(state, skill_app, reward)

        skill_app.train_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


##### Thoughts on optimization for later ##### 
'''
Time Breakdown:
    52% Act
        40% predict 
            34% transform
            65% predict
        12% get_matches
            encode_relative
    48% Train
        16% ifit
            10% transform
            6% fit
        13% explain from skills
        5% induce skill
        3% standardize SAI
        5% standardize state


-Need to make input state update incrementally

-Vectorizer: Could avoid re-fetching from dictionaries in Vectorizer by 
caching idrecs of the input memset similar to fact_ptrs data
structure in memset.
    -Note wouldn't help unless featurized state could be made to update incrementally


Thoughts on what is going on w/ When:
1) Lack of explicit null
2) Inclusion of "value":  maybe should be decremented


'''


