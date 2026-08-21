try:
    a = int(input("a = "))
    b = int(input("b  = "))
    c = a / b
    # print(x)
except ZeroDivisionError:
    print("z")
except ValueError:
    print("=======v")
except Exception as e:
    print(e.args)
    import traceback
    print(traceback.format_exc())
    raise Exception
else:
    print('==else')

finally:
    print("finally")



class SchoolNameError(Exception):
    def __init__(self, msg:str):
        super().__init__("[School]" + msg)

# raise SchoolNameError("to long")

