import cre
from cre import Func
from ai2t.shared.extending import registries, new_register_decorator, new_register_all
from ai2t.env.environment import TextField

register_func = new_register_decorator("func", full_descr="Func")
register_all_funcs = new_register_all("func", types=[Func], full_descr="Func")

# Most of the standard functions are CCRE builtins (C++), registered here
#  under AI2T's names. A Func coerces its arguments to its arg types, so
#  e.g. Add takes the string value of a TextField as a float.
Equals = cre.EqualsStr
Add = cre.AddFloat
Add3 = cre.Add3
Subtract = cre.SubtractFloat
Multiply = cre.MultiplyFloat
Divide = cre.DivideFloat
FloorDivide = cre.FloorDivideFloat
Modulus = cre.ModuloFloat
Square = cre.Square
Power = cre.PowFloat
Increment = cre.IncrementFloat
Decrement = cre.DecrementFloat
Log2 = cre.Log2
Cos = cre.Cos
Sin = cre.Sin
Mod10 = cre.Mod10
Div10 = cre.Div10
Copy = cre.Copy
Half = cre.Half
Double = cre.Double
OnesDigit = cre.OnesDigit
TensDigit = cre.TensDigit

### Special Functions for Fractions
###  --typically can be replaced with Multiply
ConvertNumerator = cre.ConvertNumerator

@Func(float, [float, float], short_str_template="{0} + {1}", commutes=True)
def AddPositive(a, b):
    if(not (a >= 0 and b >= 0)):
        raise ValueError()
    return a + b

@Func(str, [str, str], short_str_template="{0} + {1}")
def Concatenate(a, b):
    return a + b

@Func(float, [TextField, TextField], short_str_template="Cross({0} * {1})")
def CrossMultiply(a, b):
    if('den' in a.id and 'den' in b.id):
        raise ValueError()
    if('num' in a.id and 'num' in b.id):
        raise ValueError()
    return (float(a.value) * float(b.value))

@Func(float, [TextField, TextField], short_str_template="Across({0} * {1})")
def AcrossMultiply(a, b):
    if('den' in a.id and 'den' not in b.id):
        raise ValueError()
    if('num' in a.id and 'num' not in b.id):
        raise ValueError()
    return (float(a.value) * float(b.value))


##### Define all Funcs above this line #####

register_all_funcs()
