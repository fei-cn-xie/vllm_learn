######################################################
# 变量类型注解
######################################################

num: int = 100
name: str = 'ewr'

hobby:list[str] = ['ok','ko', 322]

person: dict[str | int, int] = {"name" : 'zs', 23: 23}

scores: tuple[int] = (2,)

scores1: tuple[int | str, ...] = (2,3,4,5, 'st')


x = 100
######################################################
# 函数类型注解
######################################################


def test(ar: int, b: str) -> list[str | int]:
    return [ar, b]

def fa():
    pass

print(test.__annotations__)

