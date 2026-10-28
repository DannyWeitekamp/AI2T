from ai2t.shared.shared import Action, rand_agent_uid


def freeze(obj):
    """Freeze a state (dict), for memoizing."""
    if isinstance(obj, dict):
        return frozenset({k: freeze(v) for k, v in obj.items()}.items())
    if isinstance(obj, (list, tuple)):
        return tuple([freeze(v) for v in obj])
    return obj


class Memo(object):
    """
    Memorizes state-action pairs and responds with the highest reward
    demonstrated action for a given state.

    Made for testing the API.
    """
    def __init__(self, **config):
        self.uid = rand_agent_uid()
        # frozen state -> (skill_label, Action, reward)
        self.lookup = {}

    def act(self, state, return_kind='action', json_friendly=False, **kwargs):
        resp = self.lookup.get(freeze(state), None)
        if resp is None:
            return None

        skill_label, action, _ = resp
        if json_friendly:
            return {'skill_label': skill_label,
                    'selection': action.selection,
                    'action_type': action.action_type,
                    'input': action.input}
        return action

    def request(self, *args, **kwargs):
        ''' Legacy method name : pipe into act '''
        return self.act(*args, **kwargs)

    def train(self, state, action=None, reward=None, skill_label=None,
              **kwargs):
        state = freeze(state)
        action = Action(action)
        resp = self.lookup.get(state, None)

        if ((resp is None and reward > 0) or
           (resp is not None and reward >= resp[2])):
            self.lookup[state] = (skill_label, action, reward)

        elif (resp is not None and reward < 0 and
              action.as_tuple() == resp[1].as_tuple()):
            del self.lookup[state]

    def check(self, state, action=None, **kwargs):
        resp = self.lookup.get(freeze(state), None)
        if resp is None:
            return 0.0
        if Action(action).as_tuple() != resp[1].as_tuple():
            return 0.0
        return resp[2]
