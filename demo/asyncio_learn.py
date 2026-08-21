import asyncio


async def task1():
    print("Task 1 started")
    await asyncio.sleep(2)
    print("Task 1 completed")


async def task2():
    print("Task 2 started")
    await asyncio.sleep(1)
    print("Task 2 completed")
async def main():
    print("Main started")
    asyncio.create_task(task1())
    asyncio.create_task(task2())

    await asyncio.sleep(3)  # Wait for tasks to complete
    print("Main completed")
    

asyncio.run(main())

import dis

dis.dis(main)



