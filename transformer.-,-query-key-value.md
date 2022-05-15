Query，Key，Value的概念取自于信息检索系统，举个简单的搜索的例子来说。当你在某电商平台搜索某件商品（年轻女士冬季穿的红色薄款羽绒服）时，你在**搜索引擎上输入的内容便是Query，然后搜索引擎根据Query为你匹配Key（例如商品的种类，颜色，描述等**），然后根**据Query和Key的相似度得到匹配的内容（Value**)。
来源：https://zhuanlan.zhihu.com/p/48508221
可以参考下图，每一个单词都有QKV这三个向量，这里运用了注意力机制，也有是会去求其他单词和该单词的匹配度，那Q表示的就是与我这个单词相匹配的单词的属性，K就表示我这个单词的本身的属性，V表示的是我这个单词的包含的信息本身。

这三个向量都是对embedding线性运算得到的，其实就是一个矩阵乘法。参考第二张图。

![image](https://user-images.githubusercontent.com/12657295/168474429-2db555ff-4450-42f2-bac2-a9a9aab4bf66.png)

![image](https://user-images.githubusercontent.com/12657295/168474449-2009bf78-8aea-40ce-b44c-9a91357a919a.png)

————————————————
版权声明：本文为CSDN博主「yrk0556」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/yrk0556/article/details/113880985
############################
##########################


  注意力机制就是要通过训练得到一个加权，自注意力机制就是要通过权重矩阵来自发地找到词与词之间的关系。
![image](https://user-images.githubusercontent.com/12657295/168475939-75d4efb1-809c-403d-a764-58cf4f43cc3f.png)
Q就是词的查询向量，K是“被查”向量，V是内容向量。

简单来说一句话：Q是最适合查找目标的，K是最适合接收查找的，V就是内容，这三者不一定要一致，所以网络这么设置了三个向量，然后学习出最适合的Q, K, V，以此增强网络的能力。

因此肯定需要给每个input定义tensor，然后通过tensor间的乘法来得到input之间的关系。那这么说是不是给每个input定义1个tensor就够了呢？不够啊！如果每个input只有一个相应的q，那么q1和q2之间做乘法求取了a1和a2的关系之后，这个结果怎么存放怎么使用呢？而且a1和a2之间的关系是对偶的吗？如果a1找a2和a2找a1有区别怎么办？只定义一个这模型是不是有点太简单了。
![image](https://user-images.githubusercontent.com/12657295/168476039-d219cdb1-863e-4dc7-a343-905bf839cb0e.png)


一个不够就定义两个，于是有了q和k。q你可以理解为代表自己用的，用q去和别的输入找关系；k理解为给别人用的，专门对付来跟你找关系的输入。这样子，用自己的q去和别人的k（当然和自己的k也行）做乘法，就可以得到找出的关系：权重a了。

![image](https://user-images.githubusercontent.com/12657295/168476043-b63bbe28-c32d-474e-b293-bd1f448e0c25.png)

仅定义q和k两个够吗？可能也还是不够的。找出来的关系是要用的，不用等于白找。权重a是要对输入信息做加权，才能体现找到的关系的价值的。那跟输入直接加权行吗？这么做也不是不行，就是显得直接和生硬了点。所以又定义了个v。要知道，v和q、k一样，都是通过系数矩阵对输入a做乘法得到的。所以定义了个v大概等于又对a加了一层可以学习的参数，然后对经过参数调整后的a再去做加权、把通过注意力机制学到的关系给用上。所以，a和v的乘法进行加权操作，最终得到输出o

![image](https://user-images.githubusercontent.com/12657295/168476106-faa2fc48-6a2e-44f7-8a29-8c8a51b8483f.png)
综上，定义这3个tensor，一方面是为了学习输入之间的关系、找到和记录谁和谁的关系权重，一方面也是在合理的结构下引入了可学习的参数，使得网络具有更强的学习能力
![image](https://user-images.githubusercontent.com/12657295/168476154-ec03d790-89a1-4baf-84fe-92964bc583f5.png)
设我们想查一篇文章，我们不会直接把文章的内容打上去，而是会在搜索框输入该文章的关键字，如果我们搜不到，我们往往会再换一个关键字，直到搜到为止，那么可以让我们搜到的关键字就是最适合查找目标文章的关键字。这个最适合**查找目标文章的关键字就是Q**。

那么搜索引擎拿到我们输入的关键字Q之后，就会把**Q和库里面的文章对比，当然搜索引擎为了节省资源加快对比速度，提前把库里面的文章进行了处理提取了关键信息，关键信息有很多，那么那个关键信息能够使得搜索命中率高，那个就是最适合接收查找的关键信息，这个最适合接收查找的关键信息就是K**。

使用**Q和K计算了相似度之后得到score，这就是相似度评分，之后有了相似度评分，就可以把内容V加权回去了**。

由于计算**Q、K、V的矩阵是可以学习的，因此网络可以自己学习出要怎么样安排Q、K、V**。
![image](https://user-images.githubusercontent.com/12657295/168477121-b0e89b29-350b-4edd-87f2-d7ac59ea4455.png)

既然K和Q差不多（唯一区别是W_k和W_Q权值不同），直接拿K自己点乘就行，何必再创建一个Q？

先从点乘的物理意义说，两个向量的点乘表示两个向量的相似度。
Q，K，V物理意义上是一样的，都表示同一个句子中不同token组成的矩阵。矩阵中的每一行，是表示一个token的word embedding向量。
简单的说，K和Q的点乘是为了计算一个句子中每个token相对于句子中其他token的相似度，这个相似度可以理解为attetnion score，关注度得分。

假设一个句子"Hello, how are you?"长度是6，embedding维度是300，那么Q，K，V都是(6, 300)的矩阵

比如说 "Hello, how are you?"这句话，当前token为”Hello"的时候，我们可以知道”Hello“对于” , “, "how", "are", "you", "?"这几个token对应的关注度是多少。有了这个attetnion score，可以知道处理到”Hello“的时候，模型在关注句子中的哪些token。

这个attention score是一个(6, 6)的矩阵。每一行代表每个token相对于其他token的关注度。

虽然有了attention score矩阵，但是这个矩阵是经过各种计算后得到的，已经很难表示原来的句子了。然而V还代表着原来的句子，所以我们拿这个attention score矩阵与V相乘，得到的是一个加权后结果。也就是说，原本V里的各个单词只用word embedding表示，相互之间没什么关系。但是经过与attention score相乘后，V中每个token的向量（即一个单词的word embedding向量），在300维的每个维度上（每一列）上，都会对其他token做出调整（关注度不同）。与V相乘这一步，相当于提纯，让每个单词关注该关注的部分。

好了，该解释为什么不把K和Q用同一个值了。

经过上面的解释，我们知道K和Q的点乘是为了得到一个attention score 矩阵，用来对V进行提纯。K和Q使用了不同的W_k, W_q来计算，可以理解为是在不同空间上的投影。正因为有了这种不同空间的投影，增加了表达能力，这样计算得到的attention score矩阵的泛化能力更高。这里解释下我理解的泛化能力，因为K和Q使用了不同的W_k, W_q来计算，得到的也是两个完全不同的矩阵，所以表达能力更强。

但是如果不用Q，直接拿K和K点乘的话，你会发现attention score 矩阵是一个对称矩阵。如果令Q=K，那么得到的模型大概率会得到一个类似单位矩阵的attention矩阵，这样self-attention就退化成一个point-wise线性映射。因为是同样一个矩阵，都投影到了同样一个空间，所以泛化能力很差。这样的矩阵导致对V进行提纯的时候，效果也不会好。


————————————————
版权声明：本文为CSDN博主「魔都Vincent」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/zwqjoy/article/details/120285123

————————————————
版权声明：本文为CSDN博主「魔都Vincent」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/zwqjoy/article/details/120285123



————————————————
版权声明：本文为CSDN博主「魔都Vincent」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/zwqjoy/article/details/120285123




————————————————
版权声明：本文为CSDN博主「魔都Vincent」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/zwqjoy/article/details/120285123




Attention中Q、K、V是什么？
首先Attention的任务是获取局部关注的信息。Attention的引入让我们知道输入数据中，哪些地方更值得关注。
对于Q(uery)、K(ey)、V(alue)的解释，知其然而知其所以然。
首先**Q、K、V都源于输入特征本身，是根据输入特征产生的向量**，但目前我们现在无需关注是如何产生这组向量的。
V可以看做表示单个输入特征的向量。当我们直接把一组V输入到网络中进行训练，那这个网络就是没有引入Attention的网络。但如果引入Attention，需要将这组V分别乘以一组权重W(Q,K)，那么就可以做到关注局部的输入特征。
**W(Q,K)是什么？W(Q,K)是计算Q、K之间的相似度。常见的方式有dot-product attention和additive attention，前者是点积运算，后者是通过一个hidden layer的网络计算**。
即：V是表示输入特征的向量，Q、K是计算Attention权重的特征向量。它们都是由输入特征得到的。Attention(Q,K,V)是根据关注程度对V乘以相应权重。
Attention机制中的Q,K,V即是，我们对当前的Query和所有的Key计算相似度，将这个相似度值通过Softmax层进行得到一组权重，根据这组权重与对应Value的乘积求和得到Attention下的Value值。

![image](https://user-images.githubusercontent.com/12657295/168474791-929ee3bf-4a3f-4bd5-a908-bee34309e3eb.png)
和这个图表现出的一样。QKV这种可以算作Attention机制中最基本的思想。

示例1 Self-Attention之打野捉上单被反杀了怎么办
大部分人在讲Attention时都会讲到Self-Attention，毕竟这也是经典了。
而当我们打游戏出现打野来上被他反杀这种现象时，我们的第一反应是：在NLP中，我们能否通过语言理解去做到，这个他指的是上单还是打野？

![image](https://user-images.githubusercontent.com/12657295/168474906-759299a7-30f5-4341-b7fa-f3f285ef6a0c.png)


么在Self-Attention中的做法是：
1、根据这个句子得到打野、上、他的embedding，在下图表示为e 1 、 e 2 、 e 3 e_{1}、e_{2}、e_{3}e 
1
​
 、e 
2
​
 、e 
3
​
  。
2、将e通过不同的线性变换Q、K、V。（注意理解：所有的e到Q或K或V都采取相同的线性变换，而e到Q和K和V采取不同的线性变换。）实际上这里把Q、K、V都看做与e一样的话可能更好理解。
3、根据Q 3 Q_{3}Q 
3
​
 分别与K 1 、 K 2 K_{1}、K_{2}K 
1
​
 、K 
2
​
 计算相似程度即Attention值，得到A 1 , 3 、 A 2 , 3 A_{1,3}、A_{2,3}A 
1,3
​
 、A 
2,3
​
 。
4、A t t e n t i o n V 3 = ( A 1 , 3 + A 2 , 3 + 1 ) ⋅ V 3 Attention V_{3}=(A_{1,3}+A_{2,3}+1)\cdot V _{3}AttentionV 
3
​
 =(A 
1,3
​
 +A 
2,3
​
 +1)⋅V 
3
​
 。
A t t e n t i o n V 3 Attention V_{3}AttentionV 
3
​
 向量中包括了这样的信息：他更可能指代上单，而不是打野。
总结：这里的Q、K、V是根据单词embedding的线性变换得到的。
图有点丑抱歉


示例2 推荐系统之NASR——我们更关注哪些用户历史数据
用电影这个事例来解释：在一个人的观影生涯中，观看影片的顺序是比较重要的。当推荐系统对某人推荐电影时，这一点就很重要了：我们有这个人观影数据，该怎么判断他看过的哪些电影对他当前的偏好影响最大？
下图是NASR的模型，但我们只需要关注到Attention的部分（红色方框）。


![image](https://user-images.githubusercontent.com/12657295/168475092-8bdba5a6-3829-4370-b14f-05e9540389c5.png)

我们知道RNN网络可以对序列进行建模。这里的Attention即是：通过RNN网络获得整个序列的建模ht，然后计算ht与hi(i=1,2,3…)的相似度，再而计算相应Attention权重。
这里的Q：整个序列向量ht。K：部分序列(1~i)向量hi 。V：部分序列(1~i)向量hi。
如果hi与ht相似度高，代表序列(1~i)在整个序列建模中起到了重要的作用。
得到的Attention V 向量则包括了用户对哪些观看过的电影更感兴趣的信息。


![image](https://user-images.githubusercontent.com/12657295/168475107-f66e6763-5f7c-4410-9140-6d33e7483ef2.png)


结果可以理解为最近的观看的电影通常很重要，以前观看的电影也偶尔会很重要
————————————————
版权声明：本文为CSDN博主「Rulcy」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/weixin_44371912/article/details/116278561
————————————————
版权声明：本文为CSDN博主「Rulcy」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/weixin_44371912/article/details/116278561
