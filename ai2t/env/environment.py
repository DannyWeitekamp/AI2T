from cre import FactType, AND
from ai2t.shared.extending import new_register_decorator, new_register_all


# NOTE : env_config might be unecessary
# Env Config 
register_env_config = new_register_decorator("env_config", full_descr="environment configuration")



# Fact
register_fact = new_register_decorator("fact", full_descr="fact type")
register_all_facts = new_register_all("fact", types=[FactType], full_descr="fact type")

# Fact set
register_fact_set = new_register_decorator("fact_set", full_descr='fact set')

# Base Constraints
register_constraints = new_register_decorator("constraint", full_descr="base constraint")



with register_all_facts as HTML_fact_types:
    # Only members marked visible are flattened into when-features (as in
    #  numba-CRE, where visible defaulted to False; in CCRE it defaults True).
    Component = FactType("Component", {
        "id" : (str, {"unique_id" : True, "visible" : False}),
        "above" : ("Component", {"relational" : True, "visible" : False}),
        "below" : ("Component", {"relational" : True, "visible" : False}),
        "left": ("Component", {"relational" : True, "visible" : False}),
        "right" : ("Component", {"relational" : True, "visible" : False}),
        "parents" : ("List[Component]", {"visible" : False}),
    })

    # Values are strings; a Func taking floats coerces them when called.
    TextField = FactType("TextField", {
        "value" : (str, {"visible" : True, "semantic" : True}),
        "locked" : (bool, {"visible" : True}),
    }, inherits_from=Component)

    MathField = FactType("MathField", {
        "value" : (str, {"visible" : True, "semantic" : True}),
        "locked" : (bool, {"visible" : True}),
    }, inherits_from=Component)

    Label = FactType("Label", {
        "value" : (str, {"visible" : True, "semantic" : True}),
        "locked" : (bool, {"visible" : True}),
    }, inherits_from=Component)

    Button = FactType("Button", {}, inherits_from=Component)

    Container = FactType("Container", {
        "children" : ("List[Component]", {"visible" : False}),
    }, inherits_from=Component)

    # Show facts concisely: by id in short strings (e.g. inside other facts).
    for _typ in (Component, TextField, MathField, Label, Button, Container):
        _typ.set_short_str_template("{id}")
    TextField.set_default_str_template("TextField(id={id}, value={value}, locked={locked})")
    Button.set_default_str_template("Button(id={id})")
    Component.set_default_str_template("Component(id={id})")
    del _typ

register_fact_set(name='html')(HTML_fact_types)

# Values for members a state leaves out. (numba-CRE zero-initialized members;
#  in CCRE an unset member is Undef, which e.g. `locked == False` rejects.)
MEMBER_DEFAULTS = {
    "TextField" : {"value" : "", "locked" : False},
    "MathField" : {"value" : "", "locked" : False},
    "Label" : {"value" : "", "locked" : False},
}

def fill_member_defaults(state_dict):
    ''' Set the members MEMBER_DEFAULTS gives that each object of
        `state_dict` (id -> attribute dict) leaves out. Modifies it in place. '''
    for obj in state_dict.values():
        for attr, val in MEMBER_DEFAULTS.get(obj.get("type"), {}).items():
            if(obj.get(attr, None) is None):
                obj[attr] = val
    return state_dict
# with register_all_actions as HTML_action_types:


@register_constraints(name='none')
def default_constraints(_vars):
    sel, args = _vars[0], _vars[1:]

    return AND(sel, *args)

@register_constraints(name='html')
def html_constraints(_vars):
    sel, args = _vars[0], _vars[1:]
    conds = default_constraints(_vars)
        
    if(sel.get_base_type().name == "TextField"):
        conds &= (sel.locked == False)

    for arg in args:
        if(arg.get_base_type().name == "TextField"):
            conds &= (arg.value != '')

    return conds


# -------------------------
#  : ActionType
# NOTE: work in progress 

class ActionType(object):
    def __init__(self, name, input_spec, apply_expected_change):
        self.name = name
        self.input_spec = input_spec
        self.apply_expected_change = apply_expected_change

    def predict_state_change(self, state, sai):
        cpy = state.copy()
        selection = cpy.get_fact(id=sai.selection)
        self.apply_expected_change(cpy, selection, sai.input)
        return cpy

    def __getitem__(self, attr):
        return self.input_spec[attr]

    def get(self,attr,default):
        return self.input_spec.get(attr,default)

    def __str__(self):
        return self.name

    def __repr__(self):
        return f"ActionType(name={self.name}, spec={self.input_spec})"

def define_action_type(name, input_spec, *args):
    def wrapper(apply_expected_change):
        return ActionType(name, input_spec, apply_expected_change)
    if(len(args) > 0):
        return wrapper(*args)
    else:
        return wrapper


# NOTE : action might be unecessary
# Action
register_action_type = new_register_decorator("action_type", full_descr="action type")
register_all_action_types = new_register_all("action_type", types=[ActionType], full_descr="action type")

# Action Set
register_action_type_set = new_register_decorator("action_type_set", full_descr='action type set')



with register_all_action_types as HTML_action_type_set:
    # NOTE need to 

    @define_action_type("PressButton", 
        {'type' : int, "semantic" : False}
        )
    def PressButton(wm, selection, inp):
        pass

    @define_action_type("ButtonPressed", 
        {'type' : int, "semantic" : False}
        )
    def ButtonPressed(wm, selection, inp):
        pass

    @define_action_type("UpdateTextArea", 
        {'type' : str, "semantic" : True}
        )
    def UpdateTextArea(wm, selection, inp):
        wm.modify(selection, 'value', inp)
        wm.modify(selection, 'locked', True)

    @define_action_type("UpdateTextField", 
        {'type' : str, "semantic" : True}
        )
    def UpdateTextField(wm, selection, inp):
        wm.modify(selection, 'value', inp)
        wm.modify(selection, 'locked', True)

    @define_action_type("input change", 
        {'type' : str, "semantic" : True}
        )
    def input_change(wm, selection, inp):
        wm.modify(selection, 'value', inp)
        wm.modify(selection, 'locked', True)

    @define_action_type("UpdateField", 
        {'type' : str, "semantic" : True}
        )
    def UpdateField(wm, selection, inp):
        wm.modify(selection, 'value', inp)
        wm.modify(selection, 'locked', True)

HTML_action_type_set = {x.name: x for x in HTML_action_type_set}
# HTML_action_type_set = {
#     "UpdateTextField" : UpdateTextField,
#     "UpdateField" : UpdateTextField,

#     "PressButton" : PressButton,
#     "ButtonPressed" : PressButton,
# }
register_action_type_set(name='html')(HTML_action_type_set)
