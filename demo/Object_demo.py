# 三种访问权限
import sys

class Person:
    def __init__(self, name, age) -> None:
        self.name = name  # 公有属性: 当前类、子类、类外部都可以访问
        self._age = age   # 受保护属性：当前类、子类可以访问，类外部不推荐访问
        self.__salary = 5000  # 私有属性： 当前类可以访问，子类和类外部不能访问

    def get_salary(self):
        return self.__salary

    def set_salary(self, salary):
        if salary > 0:
            self.__salary = salary
        else:
            print("Salary must be positive.")

    def __test(self):
        print("This is a private method.")

    def _test1(self):
        print("This is a protected method.")

    def test2(self):
        print("This is a public method.")
        self.__test()  # 私有方法可以在类内部访问
        print("Accessing private method from public method.")
    
    def __str__(self):
        return f"Person(name={self.name}, age={self._age}, salary={self.__salary})"

    def __len__(self):
        return len(self.name) + self._age

    # def __del__(self):
    #     print(f"Deleting Person object: {self.name}")

    def __lt__(self, other):
        return self._age < other._age

    def __eq__(self, other):
        return self.name == other.name and self._age == other._age

    def __gt__(self, other):
        return self._age > other._age

    def __le__(self, other):

        return self._age <= other._age

    def __ge__(self, other):
        return self._age >= other._age

    def __ne__(self, other):
        return self.name != other.name or self._age != other._age

    def __add__(self, other):
        return self._age + other._age

    @property
    def age(self):
        return self._age

    @age.setter
    def age(self, value):
        if value > 0:
            self._age = value
        else:
            print("Age must be positive.")


    def __enter__(self):
        print("Entering context manager.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        print("Exiting context manager.")

    def __getattr__(self, name):
        
        return f"你访问的属性不存在：Accessing attribute: {name}"



p = Person("Alice", 30)

print(p.name)  # 公有属性可以直接访问
print(p._age)  # 受保护属性可以访问，但不推荐 
# print(p.__salary)  # 私有属性不能直接访问，会报错
p.test2()
p._Person__test()  # 可以通过类名访问私有方法，但不推荐

print("="*20)
print(p)  # 使用 __str__ 方法输出对象信息

print("="*20)
print(len(p))  # 使用 __len__ 方法获取对象长度

print("="*20)
p2 = Person("Bob", 25)
print(p < p2)  # 使用 __lt__ 方法比较对象
print(p == p2)  # 使用 __eq__ 方法比较对象
print(p > p2)  # 使用 __gt__ 方法比较对象
print(p <= p2)  # 使用 __le__ 方法比较对象
print(p >= p2)  # 使用 __ge__ 方法比较对象
print(p != p2)  # 使用 __ne__ 方法比较对象
print(p + p2)  # 使用 __add__ 方法相加对象


def Fun():
    pass

print("="*20)
with Person("Charlie", 28) as p3:
    print(p3.name)
    print(p3.age)

print("="*20)

p.tom
print(Fun.__class__)
print(issubclass(Fun.__class__, object))  # True
print(issubclass(Person, object))  # True
# print(issubclass(Fun, object))  # True
print(issubclass(int, object))  # True
print(issubclass(str, object))  # True
print(issubclass(list, object))  # True
