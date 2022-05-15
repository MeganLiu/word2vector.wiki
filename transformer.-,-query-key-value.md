Query，Key，Value的概念取自于信息检索系统，举个简单的搜索的例子来说。当你在某电商平台搜索某件商品（年轻女士冬季穿的红色薄款羽绒服）时，你在搜索引擎上输入的内容便是Query，然后搜索引擎根据Query为你匹配Key（例如商品的种类，颜色，描述等），然后根据Query和Key的相似度得到匹配的内容（Value)。
来源：https://zhuanlan.zhihu.com/p/48508221
可以参考下图，每一个单词都有QKV这三个向量，这里运用了注意力机制，也有是会去求其他单词和该单词的匹配度，那Q表示的就是与我这个单词相匹配的单词的属性，K就表示我这个单词的本身的属性，V表示的是我这个单词的包含的信息本身。

这三个向量都是对embedding线性运算得到的，其实就是一个矩阵乘法。参考第二张图。

![image](https://user-images.githubusercontent.com/12657295/168474429-2db555ff-4450-42f2-bac2-a9a9aab4bf66.png)

![image](https://user-images.githubusercontent.com/12657295/168474449-2009bf78-8aea-40ce-b44c-9a91357a919a.png)

————————————————
版权声明：本文为CSDN博主「yrk0556」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/yrk0556/article/details/113880985
————————————————
版权声明：本文为CSDN博主「yrk0556」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
原文链接：https://blog.csdn.net/yrk0556/article/details/113880985