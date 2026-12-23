const datasetFiles = new Map<string, File>()

function fileKey(workspaceKey: string, datasetId: number) {
  return `${workspaceKey}:${datasetId}`
}

export function retainDatasetFile(workspaceKey: string, datasetId: number, file: File) {
  datasetFiles.set(fileKey(workspaceKey, datasetId), file)
}

export function getRetainedDatasetFile(workspaceKey: string, datasetId: number) {
  return datasetFiles.get(fileKey(workspaceKey, datasetId))
}

export function clearRetainedDatasetFiles(workspaceKey: string) {
  const prefix = `${workspaceKey}:`
  for (const key of datasetFiles.keys()) {
    if (key.startsWith(prefix)) datasetFiles.delete(key)
  }
}
