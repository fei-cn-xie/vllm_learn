
a = 666
b = a
print(id(a))
print(id(b))
a = 888
print(id(a))
print(id(b))

arr = ["1", "2", "san"]

print(id(arr))

arr[0] = ["23"]
print(id(arr))

class Person:
    pass


p = Person()
p.name = "zs"

print(p.name)


print("="*30)

def func1():
    pass

func1.name = "FunctionDemo"
func1.version = 1.0

print(func1.__name__)
print(func1.version)


print("="*30)

def func2(data):
    print(f"修改前{data}")
    data = 100
    print(f"修改后{data}")

a = 444
func2(a)
print(a)

