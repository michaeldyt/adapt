// Local evaluation entry point; does not change scene assets or agent logic.
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
public static class LocalMacRepro
{
    public static void StartEvaluation()
    {
        EditorSceneManager.OpenScene("Assets/ML-Agents/Examples/Walker/Scenes/Walker.unity");
        Debug.Log("Local Mac evaluation: opening Walker and entering Play mode.");
        EditorApplication.isPlaying = true;
    }
}
