Transformer由论文《Attention is All You Need》提出，现在是谷歌云TPU推荐的参考模型。论文相关的Tensorflow的代码可以从GitHub获取，其作为Tensor2Tensor包的一部分。哈佛的NLP团队也实现了一个基于PyTorch的版本，并注释该论文。

在本文中，我们将试图把模型简化一点，并逐一介绍里面的核心概念，希望让普通读者也能轻易理解。

Attention is All You Need：https://arxiv.org/abs/1706.03762

从宏观的视角开始
首先将这个模型看成是一个黑箱操作。在机器翻译中，就是输入一种语言，输出另一种语言。
![image](https://user-images.githubusercontent.com/12657295/168120898-c38cc713-d5c6-4e72-9968-a997624033a6.png)


那么拆开这个黑箱，我们可以看到它是由编码组件、解码组件和它们之间的连接组成
![image](https://user-images.githubusercontent.com/12657295/168120970-29534e23-a8f8-40b5-94ab-62e8e9dbd2e2.png)

编码组件部分由一堆编码器（encoder）构成（论文中是将6个编码器叠在一起——数字6没有什么神奇之处，你也可以尝试其他数字）。解码组件部分也是由相同数量（与编码器对应）的解码器（decoder）组成的。

![image](https://user-images.githubusercontent.com/12657295/168121078-b2b868aa-1db7-4ef7-a435-85c207419b05.png)

所有的编码器在结构上都是相同的，但它们没有共享参数。每个解码器都可以分解成两个子层。
![image](https://user-images.githubusercontent.com/12657295/168121188-a219b887-f368-4e62-b1ed-0f0f347249e5.png)

————————————————
版权声明：本文为CSDN博主「龙心尘」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/longxinchen_ml/article/details/86533005