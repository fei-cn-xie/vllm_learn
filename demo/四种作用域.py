# Python 的四种作用域：LEGB
# 查找顺序：Local（局部） -> Enclosing（外层函数）
# -> Global（全局） -> Built-in（内置）

# G：全局作用域。模块中的变量可以被函数读取。
scope_name = "global"


def show_global_scope():
	# 函数内部没有同名局部变量，因此读取全局变量。
	print(f"全局作用域: {scope_name}")


def show_local_scope():
	# L：局部作用域。变量只在当前函数调用期间存在。
	local_name = "local"
	print(f"局部作用域: {local_name}")


def show_enclosing_scope():
	# E：外层函数作用域。内部函数可以读取外层函数的变量。
	enclosing_name = "enclosing"

	def inner():
		print(f"外层函数作用域: {enclosing_name}")

	inner()


def show_builtin_scope():
	# B：内置作用域。print、len 等名称来自 Python 内置命名空间。
	values = [10, 20, 30]
	print(f"内置作用域: len(values) = {len(values)}")


def global_keyword_demo():
	# global 允许函数修改模块级全局变量。
	global scope_name
	scope_name = "changed global"


def nonlocal_keyword_demo():
	# nonlocal 允许内部函数修改最近一层外部函数的变量。
	count = 0

	def increase():
		nonlocal count
		count += 1
		return count

	print(f"nonlocal 第一次修改: {increase()}")
	print(f"nonlocal 第二次修改: {increase()}")


def local_shadows_global():
	# 局部变量会遮蔽同名的全局变量，但不会改变全局变量。
	scope_name = "local shadows global"
	print(f"局部变量遮蔽全局变量: {scope_name}")


show_local_scope()
show_enclosing_scope()
show_global_scope()
show_builtin_scope()
local_shadows_global()
global_keyword_demo()
show_global_scope()
nonlocal_keyword_demo()